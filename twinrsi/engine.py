"""Fast contact physics of the station: MuJoCo, compiled from the same USD that Isaac renders. Needs the mujoco package.

Isaac stays the renderer and the independent second opinion; the many repeated trials run here, some hundred times faster
than real time per core. Joint drives only follow the response of servo.py, which carries everything measured about the
arm. Static triangle meshes that are not convex (curtains, stands) are left out and listed in ``Station.skipped``.
"""

from dataclasses import dataclass, field
import mujoco as mj
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from .common import require

DRIVE_HZ, ARMATURE = 25.0, 1.0  # natural frequency (critically damped) and reflected inertia of the simulated joints
FINGER = 0.05  # kg, the same for a gripper slide
KP, KV = ARMATURE * (2 * np.pi * DRIVE_HZ) ** 2, 2 * ARMATURE * 2 * np.pi * DRIVE_HZ
LEAD = KV / KP  # s; position + LEAD * velocity as the target makes the drive follow a moving reference without lag
ROBOT = "/World/robot"
ARM, FIXTURE, OTHER, LOOSE = 1, 4, 2, 8  # collision classes: first arm, statics, second arm, loose objects


@dataclass
class Station:
    model: mj.MjModel
    joints: list  # names in the order of qpos
    arm: np.ndarray  # qpos / actuator indices of the revolute joints, first side first
    fingers: np.ndarray  # and of the gripper slides
    skipped: list = field(default_factory=list)


def _matrix(p, r):
    m = Gf.Matrix4d().SetRotate(Gf.Quatd(r))
    m.SetTranslateOnly(Gf.Vec3d(p))
    return np.array(m).T


def _pose(m):
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(m[:3, :3]).ravel())
    return dict(pos=m[:3, 3].copy(), quat=q)


def _points(prim, cache, inverse):
    """All mesh vertices (or cube corners) at and below ``prim`` in the frame ``inverse`` maps world into."""
    out = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        elif p.IsA(UsdGeom.Cube):
            s = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
            v = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
        else:
            continue
        m = inverse @ np.array(cache.GetLocalToWorldTransform(p)).T
        out.append(v @ m[:3, :3].T + m[:3, 3])
    return np.vstack(out) if out else np.zeros((0, 3))


def _solid(spec, body, name, pts, **flags):
    """A box where the points are the corners of an upright one, else their convex hull."""
    lo, hi = pts.min(0), pts.max(0)
    corner = np.minimum(np.abs(pts - lo), np.abs(pts - hi)).max() < 1e-5
    if corner and len(np.unique(np.round(pts, 5), axis=0)) == 8:
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2, pos=(hi + lo) / 2, **flags)
        return
    spec.add_mesh(name=name, uservert=np.unique(np.round(pts, 6), axis=0).ravel())
    body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, **flags)


def compile_station(scene, sides=("left", "right"), absent=(), dt=0.001, dress=None, movable=None, joint_range=None):
    """``absent``: prims of the scene that were not there (switched off, the file is not touched). ``movable``: name ->
    prim path of a static group that becomes a mocap body, to be shifted between trials. ``dress(spec)`` adds what the task
    needs before compiling. ``joint_range``: (lower, upper) of the arm joints where the CAD's limits are not the arm's."""
    st = Usd.Stage.Open(str(scene))
    st.SetEditTarget(st.GetSessionLayer())
    for path in absent:
        require(st.GetPrimAtPath(path), f"{path} is not in the scene")
        st.GetPrimAtPath(path).SetActive(False)
    cache = UsdGeom.XformCache(0)
    spec = mj.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = dt
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 20
    spec.option.enableflags |= getattr(mj.mjtEnableBit, "mjENBL_MULTICCD", 0)  # always on in newer versions
    solid = dict(solref=[2 * dt, 1], solimp=[0.95, 0.99, 0.0005, 0.5, 2], condim=4, friction=[0.9, 0.005, 0.0001])
    skipped = []
    # statics
    flags = dict(solid, contype=FIXTURE, conaffinity=ARM | OTHER | LOOSE)
    groups = {
        path: spec.worldbody.add_body(name=name, mocap=True) for name, path in (movable or {}).items()
    }
    for p in st.Traverse():
        path = str(p.GetPath())
        if path.startswith(ROBOT) or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        convex = p.IsA(UsdGeom.Cube) or p.GetAttribute("physics:approximation").Get() == "convexHull"
        if not convex:
            skipped.append(path)
            continue
        body = next((b for root, b in groups.items() if path.startswith(root + "/")), spec.worldbody)
        _solid(spec, body, path, _points(p, cache, np.eye(4)), **flags)
    # arms
    names, arm, fingers = [], [], []
    links = {}
    for p in Usd.PrimRange(st.GetPrimAtPath(ROBOT)):
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            a, b = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            if a and b:
                links.setdefault(str(a[0]), []).append((p, j, str(b[0])))
    for order, side in enumerate(sides):
        flags = dict(solid, contype=(ARM, OTHER)[order], conaffinity=FIXTURE | LOOSE | (OTHER, ARM)[order])
        root = f"{ROBOT}/{side}_arm_base"
        world = np.array(cache.GetLocalToWorldTransform(st.GetPrimAtPath(root))).T
        body = spec.worldbody.add_body(name=side + "_arm_base", **_pose(world))
        todo = [(root, body)]
        while todo:
            path, body = todo.pop(0)
            prim = st.GetPrimAtPath(path)
            inverse = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(prim)).T)
            for k, c in enumerate(q for q in Usd.PrimRange(prim) if q.HasAPI(UsdPhysics.CollisionAPI)):
                pts = _points(c, cache, inverse)
                if len(pts) and UsdPhysics.CollisionAPI(c).GetCollisionEnabledAttr().Get() is not False:
                    _solid(spec, body, f"{prim.GetName()}/{k}", pts, **flags)
            for p, j, child in links.get(path, ()):
                t0 = _matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
                t1 = _matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
                name = child.split("/")[-1]
                sub = body.add_body(name=name, gravcomp=1, **_pose(t0 @ np.linalg.inv(t1)))
                mass = UsdPhysics.MassAPI(st.GetPrimAtPath(child))
                sub.explicitinertial = True
                sub.mass = mass.GetMassAttr().Get()
                sub.ipos = mass.GetCenterOfMassAttr().Get()
                sub.inertia = mass.GetDiagonalInertiaAttr().Get()
                r = mass.GetPrincipalAxesAttr().Get()
                sub.iquat = [r.GetReal(), *r.GetImaginary()]
                if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
                    hinge = p.IsA(UsdPhysics.RevoluteJoint)
                    joint = (UsdPhysics.RevoluteJoint if hinge else UsdPhysics.PrismaticJoint)(p)
                    limit = np.array([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()], float)
                    sub.add_joint(
                        name=p.GetName(),
                        type=mj.mjtJoint.mjJNT_HINGE if hinge else mj.mjtJoint.mjJNT_SLIDE,
                        pos=t1[:3, 3],
                        axis=t1[:3, "XYZ".index(joint.GetAxisAttr().Get())],
                        range=np.radians(limit) if hinge else limit,
                        limited=True,
                        armature=ARMATURE if hinge else FINGER,
                    )
                    kp, kv, force = (KP, KV, 100.0) if hinge else (FINGER * (2 * np.pi * DRIVE_HZ) ** 2, 4 * np.pi * FINGER * DRIVE_HZ, 10.0)
                    act = spec.add_actuator(name=p.GetName(), target=p.GetName(), trntype=mj.mjtTrn.mjTRN_JOINT)
                    act.gaintype, act.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
                    act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
                    act.forcelimited, act.forcerange = True, [-force, force]
                    (arm if hinge else fingers).append(len(names))
                    names.append(p.GetName())
                todo.append((child, sub))
        slides = [names[i] for i in fingers if names[i].startswith(side)]
        if len(slides) == 2:
            pair = spec.add_equality(type=mj.mjtEq.mjEQ_JOINT, name1=slides[1], name2=slides[0])
            pair.objtype = mj.mjtObj.mjOBJ_JOINT
            pair.data[:5] = [0, 1, 0, 0, 0]
    if dress:
        dress(spec)
    model = spec.compile()
    require([model.joint(i).name for i in range(len(names))] == names, "joint order")
    if joint_range is not None:
        model.jnt_range[arm] = np.asarray(joint_range, float)[:, : len(arm)].T
    return Station(model, names, np.array(arm, int), np.array(fingers, int), skipped)


def touching(m, d, first, second=None, above=0.0):
    """Summed normal force (N) between bodies whose names start with ``first`` and with ``second`` (None: anything)."""
    total, force = 0.0, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        for x, y in ((a, b), (b, a)):
            if x.startswith(first) and (second is None or y.startswith(second)):
                mj.mj_contactForce(m, d, i, force)
                total += force[0]
                break
    return total if total > above else 0.0


def replay(station, q, v, dt, every, width=0.03):
    """Drive the arms along position and velocity references sampled every ``dt`` s. Returns the joints at every
    ``every``-th sample and, for the same moments, the contact force (N) on each arm since the previous one (its peak)."""
    m = station.model
    d = mj.MjData(m)
    n = round(dt / m.opt.timestep)
    require(abs(n * m.opt.timestep - dt) < 1e-9, "simulator step")
    lead = LEAD - (n - 1) * m.opt.timestep / 2  # the reference is held for n steps: on average it is that much early
    d.qpos[station.arm] = q[0]
    d.qpos[station.fingers] = width / 2
    d.ctrl[station.fingers] = width / 2
    d.ctrl[station.arm] = q[0]
    mj.mj_forward(m, d)
    out, force, peak = [d.qpos[station.arm].copy()], [np.zeros(2)], np.zeros(2)
    owner = np.array([0 if t == ARM else 1 if t == OTHER else -1 for t in m.geom_contype])
    f = np.zeros(6)
    for k in range(1, len(q)):
        d.ctrl[station.arm] = q[k] + lead * v[k]
        mj.mj_step(m, d, n)
        for i in range(d.ncon):
            mj.mj_contactForce(m, d, i, f)
            for g in d.contact.geom[i]:
                if owner[g] >= 0:
                    peak[owner[g]] = max(peak[owner[g]], f[0])
        if k % every == 0:
            out.append(d.qpos[station.arm].copy())
            force.append(peak.copy())
            peak[:] = 0
    return np.array(out), np.array(force)
