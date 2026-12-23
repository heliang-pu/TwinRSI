import numpy as np
import pytest
from pathlib import Path
from twinrsi.agent import compile_policy
from twinrsi.coder import expression
from twinrsi.contact import identify, fit
from twinrsi.compliance import estimate, static_interval
from twinrsi.anchor import solve
from twinrsi.asset import author
from twinrsi.common import dump, load
from twinrsi.workflow import run

DATA = Path(__file__).resolve().parents[1] / "examples/isaac-contact.json"


def test_physx_measurements(tmp_path):
    result = identify(DATA, tmp_path / "estimate")
    p = result["parameters"]
    assert p["mass_kg"] == pytest.approx(0.135, abs=5e-4)
    assert p["mu_dynamic"] == pytest.approx(0.32, abs=5e-4)
    assert p["restitution"] == pytest.approx(0.55, abs=0.005)
    assert p["mu_static"] is None
    assert len(result["refused"]) == 1 and result["check_trials"] == 5
    assert not result["automatic_material_update"]


def test_reject_duplicate_and_unknown_force(tmp_path):
    cfg = load(DATA)
    cfg["trials"][-1] = dict(cfg["trials"][0], split="check", id="other")
    dump(tmp_path / "file", cfg)
    with pytest.raises(ValueError, match="duplicate"):
        identify(tmp_path / "file", tmp_path / "fit")
    with pytest.raises(ValueError, match="insufficient force"):
        fit(
            [("slide", dict(force_n=1, accel=0))] * 3
            + [("ramp", dict(slip_force_n=1))] * 2
            + [("bounce", dict(restitution=0.25))] * 2,
            9.81,
        )


def test_static_and_compression():
    assert static_interval(
        [dict(id=i, normal_n=2, last_stick_n=0.8, first_slip_n=0.9) for i in [1, 2]]
    ) == [0.4, 0.45]
    x = np.array([0.003, 0.005, 0.004])
    v = np.array([0.01, 0, -0.01])

    def row(split):
        return dict(
            id=split,
            split=split,
            compression_m=x,
            compression_rate_m_s=v,
            normal_force_n=1200 * x + 25 * v,
        )

    result = estimate([row("fit"), row("check")])
    assert result["stiffness_n_m"] == pytest.approx(1200)
    assert result["damping_ns_m"] == pytest.approx(25)
    with pytest.raises(ValueError, match="ambiguous"):
        estimate([dict(row("fit"), compression_rate_m_s=x), row("check")])


@pytest.mark.parametrize(
    "expr",
    [
        "d.__class__",
        "d[1]",
        "import os",
        "open('x')",
        "d ** 2",
        "d / 0",
        "abs(d,prev)",
        "np.tanh(d)",
    ],
)
def test_language_rejects(expr):
    with pytest.raises((ValueError, SyntaxError)):
        expression(expr)


def test_generated_expression():
    p = compile_policy([("expr:0.4*d + 0.1*tanh(3*d) + 0.15*(d-prev)", 1.0)])
    ref = np.array([[0.0], [0.05], [0.04]])
    assert np.array_equal(p(ref)[:2], p(ref[:2]))
    assert p(ref)[1] > ref[1]


def test_vessel_is_open(tmp_path):
    from pxr import Usd, UsdPhysics, UsdGeom

    author(
        tmp_path,
        dict(
            radius_m=0.037,
            foot_m=0.028,
            height_m=0.085,
            support_z_m=0.82,
            xy_m=[0, 0],
            support_xy_m=[0, 0],
            support_size_m=[0.2, 0.2],
        ),
        dict(
            support_thickness_mm=12,
            wall_mm=2.5,
            base_mm=3,
            mass_kg=0.08,
            dynamic_friction=0.32,
            static_friction=0.42,
            restitution=0.15,
        ),
    )
    s = Usd.Stage.Open(str(tmp_path / "asset.usda"))
    p = s.GetPrimAtPath("/World/Vessel")
    assert p.HasAPI(UsdPhysics.RigidBodyAPI) and len(p.GetChildren()) == 33
    wall = UsdGeom.Mesh(s.GetPrimAtPath("/World/Vessel/Wall1"))
    assert np.min(np.linalg.norm(np.array(wall.GetPointsAttr().Get())[:, :2], axis=1)) > 0.024


def test_silhouette_fit_isolated_pixel():
    K = np.array([[400.0, 0, 128], [0, 400.0, 128], [0, 0, 1]])
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[2, 3] = 0.6
    y, x = np.indices((256, 256))
    observations = []
    for shift in (-0.06, 0.06):
        cam = T.copy()
        cam[0, 3] = shift
        mask = np.zeros_like(x, dtype=bool)
        for z in np.linspace(0, 0.13, 14):
            mask |= ((x - 128) * (0.6 - z) / 400 + shift) ** 2 + (
                (y - 128) * (0.6 - z) / 400
            ) ** 2 < 0.04**2
        mask[0, 0] = 1
        observations.append((K, cam, mask))
    p, r = solve([0.02, 0.01, 0.035, 0.08], observations, 0)
    assert r["candidate"]["p95_px"] < 2 and abs(p[2] - 0.04) < 0.004


def test_preflight_before_output(tmp_path):
    spec = tmp_path / "spec.json"
    dump(spec, {k: "missing" for k in ("station", "geometry", "masks", "traces", "recipe")})
    with pytest.raises(ValueError, match="missing"):
        run(spec, tmp_path / "new", True)
    assert not (tmp_path / "new").exists()
