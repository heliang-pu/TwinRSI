"""Paired replay of a policy and its baseline on the articulated arms. No real controller interfaces.

    prepare TRACES AGENT OUT --servo SERVO    commands -> what the real arm would do with them (servo.py), hashed
    run BUNDLE INPUTS OUT                     Isaac Sim 5.1 PhysX, the independent review (GPU host)
    fast BUNDLE INPUTS OUT                    the same trials in MuJoCo, in seconds, for everyday use

Whether a replay may be believed at all is decided in decision.py, against the encoder of the real arm.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
from .common import sha, verify, load, dump, require


HZ = 250  # rate of the joint references and of the PhysX steps


def references(servo, command, settings):
    """Joint position and velocity the arm takes when it is sent ``command``, at HZ."""
    from .servo import STEP, resample, respond

    q, v = respond(servo, command, settings)
    return resample(q, v, STEP, 1 / HZ, round((len(command) - 1) * HZ / settings["hz"]) + 1)


def pack(out, trials, servo_folder, absent, **pins):
    """``trials``: name -> (reference, {label: command}, settings). Writes the hashed inputs of one replay."""
    from .servo import read

    servo = read(servo_folder)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, (ref, commands, settings) in trials.items():
        arrays = dict(reference=ref)
        for label, u in commands.items():
            q, v = references(servo, u, settings)
            arrays.update({label: u, label + "_q": q.astype("f"), label + "_v": v.astype("f")})
        np.savez(out / name, **arrays)
        files[name] = sha(out / name)
    dump(
        out / "audit.json",
        dict(files=files, hz=HZ, absent=list(absent), servo_sha256=sha(servo_folder / "servo.json"),
             range_rad=servo["range_rad"], simulation_only=True, **pins),  # fmt: skip
    )


def prepare(root, agent, out, servo, absent=None):
    from .agent import compile_policy, source
    from .dynamics import dataset

    cfg, splits = dataset(root)
    experiment = load(agent / "proposal.json")
    require(experiment["manifest_sha256"] == sha(root / "manifest.json"), "other logs than the search used")
    require(
        cfg["channels"] == [s + "_j" + str(i) for s in ("left", "right") for i in range(1, 7)],
        "channel order",
    )
    require(cfg["settings"] == load(servo / "servo.json")["settings"], "servo identified with other settings")
    program = experiment["edits"]
    policy = compile_policy(program)
    require(
        source(program) == (agent / "candidate.py").read_text()
        and sha(agent / "candidate.py") == experiment["candidate_sha256"],
        "candidate changed",
    )
    trials = {
        name: (ref, dict(baseline=ref, candidate=policy(ref)), cfg["settings"])
        for name, _, ref, _ in splits["test"]
    }
    absent = cfg.get("absent", []) if absent is None else absent
    pack(out, trials, servo, absent, candidate_sha256=experiment["candidate_sha256"])


def same_inputs(a, b, tol=1e-6):
    """Inputs prepared again (here, now) against those a saved replay was made from. The motions themselves are compared, so
    a servo file that says the same in other words (delays counted from another moment) is not a difference."""
    x, y = load(a / "audit.json"), load(b / "audit.json")
    verify(b, y["files"])
    keys = [k for k in x if k not in ("files", "servo_sha256")]
    require(
        x.keys() == y.keys() and all(x[k] == y[k] for k in keys) and x["files"].keys() == y["files"].keys(),
        "saved replay was made from other inputs",
    )
    for name in x["files"]:
        with np.load(a / name, allow_pickle=False) as p, np.load(b / name, allow_pickle=False) as q:
            require(set(p) == set(q), name)
            require(all(p[k].shape == q[k].shape and np.abs(p[k] - q[k]).max() <= tol for k in p), name + " differs")


def _report(a, inputs, errors, episodes, solver):
    aggregate = {k: _stats(np.vstack(e)) for k, e in errors.items()}
    passed = None if "candidate" not in errors else all(
        m["candidate"]["p95_deg"] < m["baseline"]["p95_deg"]
        and m["candidate"]["max_deg"] <= m["baseline"]["max_deg"]
        for m in [aggregate, *episodes.values()]
    )
    result = dict(
        aggregate=aggregate,
        episodes=episodes,
        passed=passed,
        solver=solver,
        inputs_sha256=sha(a.inputs / "audit.json"),
        job_sha256=sha(a.bundle / "job.json"),
        candidate_sha256=inputs.get("candidate_sha256"),
        servo_sha256=inputs["servo_sha256"],
        absent=inputs["absent"],
        simulation_only=True,
        physical_authorization=False,
    )
    dump(a.out / "result.json", result)
    return aggregate, passed


def _stats(err):
    from .dynamics import stats

    return stats(err)


def _trials(a):
    """Verified inputs: name, label, reference, command, joint position and velocity references."""
    inputs = load(a.inputs / "audit.json")
    verify(a.bundle, load(a.bundle / "job.json")["files"])
    verify(a.inputs, inputs["files"])
    require(inputs["hz"] == HZ, "reference rate")
    rows = []
    for name in inputs["files"]:
        with np.load(a.inputs / name, allow_pickle=False) as track:
            labels = [k for k in ("baseline", "candidate") if k in track]
            ref = track["reference"]
            for label in labels:
                u, q, v = (track[label + k] for k in ("", "_q", "_v"))
                require(ref.shape == u.shape and np.array_equal(ref[0], u[0]) and q.shape == v.shape, "mismatched trial")
                rows.append((name, label, ref, u, q, v))
    return inputs, rows


def _keep(a, errors, episodes, name, label, ref, u, actual, **more):
    require(np.isfinite(actual).all() and actual.shape == ref.shape, "nonfinite or incomplete replay")
    err = np.rad2deg(actual - ref)
    errors.setdefault(label, []).append(err)
    episodes.setdefault(name, {})[label] = _stats(err)
    np.savez_compressed(a.out / (label + "_" + name), actual=actual, reference=ref, command=u, **more)
    print("TRIAL", name, label, _stats(err), flush=True)


def fast(a):
    """The trials in MuJoCo."""
    import mujoco
    from . import engine

    inputs, rows = _trials(a)
    a.out.mkdir(parents=True, exist_ok=False)
    station = engine.compile_station(
        a.bundle / "scene.usda", absent=inputs["absent"], joint_range=inputs["range_rad"]
    )
    errors, episodes = {}, {}
    for name, label, ref, u, q, v in rows:
        actual, force = engine.replay(station, q, v, 1 / HZ, (len(q) - 1) // (len(ref) - 1))
        _keep(a, errors, episodes, name, label, ref, u, actual, contact_n=force)
    return _report(a, inputs, errors, episodes, "MuJoCo " + mujoco.__version__)


def measure(a):
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import open_stage
    from pxr import UsdPhysics, PhysxSchema, UsdGeom, Usd, Gf
    import omni.usd

    inputs, rows = _trials(a)
    require(open_stage(str((a.bundle / "scene.usda").resolve())), "open stage failed")
    st = omni.usd.get_context().get_stage()
    st.SetEditTarget(st.GetSessionLayer())
    for path_absent in inputs["absent"]:  # not on the bench when these logs were recorded
        require(st.GetPrimAtPath(path_absent), path_absent + " is not in the scene")
        st.GetPrimAtPath(path_absent).SetActive(False)
    # Preserve the original USD. PhysX needs decomposed translation and orientation ops.
    cache = UsdGeom.XformCache(0)
    poses = [
        (p, cache.GetLocalTransformation(p)[0])
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/robot"))
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    for p, m in poses:
        xf = UsdGeom.Xformable(p)
        require(abs(np.linalg.det(np.array(m)[:3, :3]) - 1) < 1e-5, "scaled body")
        xf.ClearXformOpOrder()
        o = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, "sim")
        t = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "sim")
        xf.SetXformOpOrder([t, o])
        t.Set(m.ExtractTranslation())
        o.Set(Gf.Quatf(m.ExtractRotationQuat()))
    expected = [f"{s}_joint{i}" for s in ("left", "right") for i in range(1, 7)]
    limits = dict(zip(expected, np.degrees(np.array(inputs["range_rad"]).T)))  # as the real arms have them, not the CAD
    for p in Usd.PrimRange(st.GetPrimAtPath("/World/robot")):
        if p.GetName() in limits:
            joint = UsdPhysics.RevoluteJoint(p)
            lower, upper = (float(x) for x in limits.pop(p.GetName()))
            joint.GetLowerLimitAttr().Set(lower)
            joint.GetUpperLimitAttr().Set(upper)
    require(not limits, "joints missing in the scene")
    path = "/World/robot/root_joint"
    art = PhysxSchema.PhysxArticulationAPI.Apply(st.GetPrimAtPath(path))
    art.CreateSolverPositionIterationCountAttr().Set(12)
    art.CreateSolverVelocityIterationCountAttr().Set(4)
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1 / HZ,
        rendering_dt=1 / 50,
        backend="numpy",
        device="cpu",
        physics_prim_path="/physicsScene",
    )
    world.get_physics_context().enable_gpu_dynamics(False)
    world.get_physics_context().set_solver_type("TGS")
    robot = Articulation(prim_paths_expr=path, name="bench")
    world.scene.add(robot)
    errors, summary = {}, {}
    for name, label, ref, u, q, v in rows:
        world.reset()
        dofs = list(robot.dof_names)
        indices = [dofs.index(j) for j in expected]
        require(
            len(dofs) == 16 and abs(world.get_physics_dt() - 1 / HZ) < 1e-7,
            "invalid articulation",
        )
        arm = np.isin(dofs, expected)
        robot.set_gains(
            kps=np.where(arm, 70000.0, 300.0).astype("f")[None],
            kds=np.where(arm, 1000.0, 30.0).astype("f")[None],
        )
        robot.set_max_efforts(np.where(arm, 100.0, 10.0).astype("f")[None])
        target = np.full((1, len(dofs)), 0.015, dtype="f")
        speed = np.zeros_like(target)
        target[0, indices] = q[0]
        robot.set_joint_positions(target.copy())
        robot.set_joint_velocities(speed)
        robot.set_joint_velocity_targets(speed)
        robot.set_joint_position_targets(target)
        for _ in range(50):
            world.step(render=False)
        actual = [robot.get_joint_positions()[0, indices].copy()]
        every = (len(q) - 1) // (len(ref) - 1)
        for j in range(1, len(q)):
            # the stiff drive follows a moving reference without lag only if it is told the speed as well
            target[0, indices], speed[0, indices] = q[j], v[j]
            robot.set_joint_position_targets(target)
            robot.set_joint_velocity_targets(speed)
            world.step(render=False)
            if j % every == 0:
                actual.append(robot.get_joint_positions()[0, indices].copy())
        _keep(a, errors, summary, name, label, ref, u, np.asarray(actual))
    aggregate, passed = _report(a, inputs, errors, summary, "Isaac Sim 5.1 PhysX TGS")
    print("TWINRSI_PHYSICS_DONE", aggregate, passed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["prepare", "run", "fast"])
    for name in ["bundle", "inputs", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--servo", type=Path, help="prepare: accepted output of twin servo")
    p.add_argument("--absent", action="append", metavar="PRIM",
                   help="prepare: something in the scene that was not on the bench when the logs were made")  # fmt: skip
    a = p.parse_args()
    if a.mode == "prepare":
        require(a.servo, "prepare needs --servo")
        prepare(a.bundle, a.inputs, a.out, a.servo, a.absent)
        return
    if a.mode == "fast":
        print(*fast(a))
        return
    a.out.mkdir(parents=True, exist_ok=False)
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(dict(headless=True, multi_gpu=False, limit_cpu_threads=6))
    try:
        measure(a)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
