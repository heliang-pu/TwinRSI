"""The MuJoCo side. Skipped where mujoco is not installed; scripts/test_engine.sh runs it with the bench interpreter."""

from pathlib import Path
import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402
from test_station import MODEL, station as measurements  # noqa: E402
from twinrsi import engine, measured, servo, trials  # noqa: E402
from twinrsi.bench import SPOUT_SEEN, Bench, World  # noqa: E402
from twinrsi.common import load  # noqa: E402
from twinrsi.program import check  # noqa: E402
from twinrsi.skill import PARK, Kinematics, Run  # noqa: E402

ROOT = Path(__file__).parents[1]
SCENE = ROOT / "runs/piper/bundle/scene.usda"


def cube(st, path, size, at, body=False):
    c = UsdGeom.Cube.Define(st, path)
    c.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(c)
    x.AddTranslateOp().Set(Gf.Vec3d(*at))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())


def two_link(p, sides=("left",)):
    """Two 0.3 m links, joints about z and y, on a base at z = 0.5 m, plus a table and a prop in the way."""
    st = Usd.Stage.CreateNew(str(p))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    for side in sides:
        y = 0.0 if side == "left" else -1.0
        frames = {"arm_base": (0, y, 0.5), "link1": (0, y, 0.5), "link2": (0.3, y, 0.5)}
        for name, at in frames.items():
            b = UsdGeom.Xform.Define(st, f"/World/robot/{side}_{name}")
            b.AddTranslateOp().Set(Gf.Vec3d(*at))
            UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
            m = UsdPhysics.MassAPI.Apply(b.GetPrim())
            m.CreateMassAttr(1.0)
            m.CreateCenterOfMassAttr(Gf.Vec3f(0.15, 0, 0))
            m.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.01, 0.01))
            m.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
            if name != "arm_base":
                cube(st, f"/World/robot/{side}_{name}/col", (0.26, 0.04, 0.04), (0.15, 0, 0))
        turn = Gf.Rotation(Gf.Vec3d(1, 0, 0), -90).GetQuat()  # the joint's z axis along y
        for i, (a, b, x, q) in enumerate(
            (("arm_base", "link1", 0, Gf.Quatf(1, 0, 0, 0)), ("link1", "link2", 0.3, Gf.Quatf(turn))), 1
        ):
            j = UsdPhysics.RevoluteJoint.Define(st, f"/World/robot/{side}_joint{i}")
            j.CreateBody0Rel().SetTargets([f"/World/robot/{side}_{a}"])
            j.CreateBody1Rel().SetTargets([f"/World/robot/{side}_{b}"])
            j.CreateAxisAttr("Z")
            j.CreateLocalPos0Attr(Gf.Vec3f(x, 0, 0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot0Attr(q)
            j.CreateLocalRot1Attr(q)
            j.CreateLowerLimitAttr(-170)
            j.CreateUpperLimitAttr(170)
    cube(st, "/World/table", (2, 2, 0.1), (0, 0, 0.05))
    cube(st, "/World/prop", (0.1, 0.1, 0.1), (0.42, 0.42, 0.5))
    tri = UsdGeom.Mesh.Define(st, "/World/curtain")
    UsdPhysics.CollisionAPI.Apply(tri.GetPrim())
    st.GetRootLayer().Save()
    return p


def test_same_kinematics_as_the_usd(tmp_path):
    s = engine.compile_station(two_link(tmp_path / "a.usda"), sides=("left",))
    m, d = s.model, mj.MjData(s.model)
    assert s.joints == ["left_joint1", "left_joint2"] and s.skipped == ["/World/curtain"]
    d.qpos[:] = [0.4, 0.3]
    mj.mj_forward(m, d)
    tip = d.body("left_link2").xpos + 0.3 * d.body("left_link2").xmat.reshape(3, 3)[:, 0]
    reach = 0.3 + 0.3 * np.cos(0.3)
    assert np.allclose(tip, [reach * np.cos(0.4), reach * np.sin(0.4), 0.5 - 0.3 * np.sin(0.3)], atol=1e-6)


def test_drive_follows_the_servo_and_a_prop_that_was_not_there_can_be_removed(tmp_path):
    scene = two_link(tmp_path / "a.usda")
    x = np.repeat(np.r_[np.zeros(10), np.linspace(0, 1.4, 200), np.full(100, 1.4)][:, None], 2, 1) * [1, 0]
    q, v = servo.follow(dict(delay_s=[0, 0], tau_s=[0.025] * 2, accel_rad_s2=[4.9] * 2), x)
    before = scene.read_text()
    errors, forces = [], []
    for absent in ((), ("/World/prop",)):
        s = engine.compile_station(scene, sides=("left",), absent=absent)
        got, force = engine.replay(s, q, v, servo.STEP, 10)
        errors.append(np.degrees(np.abs(got - q[::10])).max())
        forces.append(force[:, 0].max())
    assert forces[0] > 1 and errors[0] > 1  # blocked by the prop
    assert forces[1] == 0 and errors[1] < 0.1  # free: the drive adds next to nothing to the servo
    assert scene.read_text() == before
    with pytest.raises(ValueError, match="not in the scene"):
        engine.compile_station(scene, sides=("left",), absent=["/World/nothing"])


def test_the_two_arms_can_touch_each_other_but_not_themselves(tmp_path):
    s = engine.compile_station(two_link(tmp_path / "a.usda", ("left", "right")), absent=["/World/prop"])
    d = mj.MjData(s.model)
    d.qpos[:] = [0, 2.9, 0, 0]  # the left arm folded onto itself
    mj.mj_forward(s.model, d)
    assert engine.touching(s.model, d, "left") == 0
    d.qpos[:] = [-1.4, 0, 1.4, 0]
    mj.mj_forward(s.model, d)
    assert d.ncon and engine.touching(s.model, d, "left", "right") > 0


# ---- the coffee station ------------------------------------------------------------------------------------------------
def test_worlds_come_from_what_was_measured():
    m = measurements()
    assert trials.world(7, m) == trials.world(7, m)
    calm, rough = ([trials.world(s, m, stress=x) for s in range(60)] for x in (False, True))
    assert not any(names for _, names in calm) and len({w.camera_bias for w, _ in calm}) == 60
    assert len({n for _, names in rough for n in names}) > 5
    # the same seed is the same station, with or without trouble
    assert all(a.tray_bias == b.tray_bias and a.cup_xy == b.cup_xy for (a, _), (b, _) in zip(calm, rough))


def test_the_cup_is_as_wide_as_the_real_fingers_say():
    runs = [dict(touch_mm=dict(real=x, twin=62.3)) for x in (62.9, 62.5, 62.7)]
    cup = measured.cup(dict(by_hand=dict(height_mm=1)), dict(runs=runs))
    assert cup["rim_mm"]["mean"] == pytest.approx(1000 * World.rim + 0.2) and cup["height_mm"] == 1


@pytest.fixture(scope="module")
def bench():
    if not SCENE.exists():
        pytest.skip("the station's scene is on-site data and not in the repository")
    return Bench(SCENE, MODEL)


def test_the_cameras_disagree_with_the_arm_as_drawn(bench):
    w = World(cup_xy=(0.30, 0.04), tray_bias=(0.004, -0.002), camera_bias=(0.001, 0.006))
    bench.reset(w, PARK)
    assert np.allclose(bench.look() - bench.truth()[0][:2], w.tray_bias, atol=1e-9)
    bench.d.qpos[bench.cup_q : bench.cup_q + 2] = bench.base[:2] + bench.spout()
    assert np.allclose(bench.look(), SPOUT_SEEN, atol=1e-9)  # a cup under the spout is seen where the spout was seen


def test_an_arm_that_is_slower_today(bench):
    gone = []
    for share in (1.0, 0.5):
        bench.reset(World(accel_x=share), PARK)
        for _ in range(10):
            bench.tick(PARK + [0.5, 0, 0, 0, 0, 0])
        gone.append(bench.joints()[0] - PARK[0])
    assert 0.4 * gone[0] < gone[1] < 0.6 * gone[0]


def test_the_live_program_and_one_that_looks_again(bench):
    kin, off = Kinematics(bench), []
    for file in ("cup-live.json", "proposals/04-look-and-put-right.json"):
        bench.reset(World(camera_bias=(0, 0.012)), PARK)
        score = trials.judge(bench, Run(bench, kin, check(load(ROOT / "examples" / file))).go())
        assert score["why"] is None or "beside the spout" in score["why"]
        off.append(score["off_mm"])
    assert off[1] < min(off[0], 6)
