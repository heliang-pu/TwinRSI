from pathlib import Path
import shutil
import re
import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from twinrsi import paired
from twinrsi.common import dump, load, verify
from twinrsi.build import build
from twinrsi.scene import register, rigid
from twinrsi.example import init
from twinrsi.optimize import propose, decide, inputs, tune, validate_choice, search
from twinrsi.export import export

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def demo(tmp_path):
    p = tmp_path / "check"
    shutil.copytree(
        EXAMPLES / "fixture", p, ignore=shutil.ignore_patterns("decision", "replay", "result")
    )
    return p


def test_from_scratch(tmp_path):
    p = tmp_path / "scene"
    init(p)
    cfg = load(p / "project.json")
    cfg["views"]["inspection"]["intrinsics"] = [812, 823, 376, 320]
    dump(p / "project.json", cfg)
    j = build(p, p / "bundle")
    assert "references" not in str(j)
    assert j["geometry"]["fixture"]["check"]["max_mm"] < 1e-6
    assert j["geometry"]["fixture"]["extent_mm"] == pytest.approx([110, 64, 28])
    st = Usd.Stage.Open(str(p / "bundle/scene.usda"))
    assert st.GetPrimAtPath("/World/TwinRSI/fixture/Shape").HasAPI(UsdPhysics.CollisionAPI)
    c = UsdGeom.Camera.Get(st, "/World/Inspection").GetCamera(0).frustum
    m = c.ComputeViewMatrix() * c.ComputeProjectionMatrix()
    x, y, _ = m.Transform(Gf.Vec3d(0.1, 0.03, 0))
    assert [(1 + x) * 400, (1 - y) * 300] == pytest.approx(
        [376 + 812 * 0.1 / 0.82, 320 - 823 * 0.03 / 0.82]
    )
    with pytest.raises(ValueError, match="new bundle"):
        build(p, p / "bundle")


def test_geometry_rejections():
    data = dict(
        fit=[[0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0]],
        check=[[0, 0, 1, 0, 0, 0.99]],
        max_mm=1,
    )
    with pytest.raises(ValueError, match="check registration"):
        register(data)
    with pytest.raises(ValueError, match="hold out"):
        register(dict(data, check=data["fit"][:1]))
    data["fit"][2] = [2, 0, 0, 2, 0, 0]
    with pytest.raises(ValueError, match="degenerate"):
        register(data)
    with pytest.raises(ValueError):
        rigid(np.diag([1, 1, -1, 1]))


def test_starts_at_zero_and_refines():
    ev = [i / 10 for i in range(-6, 7)]
    s = search(ev, [0.4, 0.2, 0.1], lambda i: dict(mae=abs(ev[i] - 0.5)))
    assert s["ev"] == 0.5 and s["rounds"][0]["chosen"] == 0
    assert len(s["rounds"]) == 4


def test_reject_single_camera_regression():
    def row(x):
        return dict(baseline=dict(mae=10), candidate=dict(mae=x))

    assert not decide({"a": row(11), "b": row(1)}, 0.25)["accepted"]
    assert not decide({"a": row(9.9)}, 0.25)["accepted"]
    assert not decide({"a": row(10)}, 0)["accepted"]
    assert decide({"a": row(9.7), "b": row(9)}, 0.25)["accepted"]


def test_isaac_archive(demo, tmp_path):
    out = demo / "result"
    r = tune(demo, out)
    assert r["accepted"] and r["variant"] == "soft"
    assert r["mean_gain"] == pytest.approx(10.81491, abs=0.001)
    assert r["physical_authorization"] is False
    assert load(out / "profile.json")["settings"]["inspection"]["film_ev"] == -0.2
    for path in re.findall(r"\]\((evidence/[^)]+)\)", (out / "report.md").read_text()):
        assert (out / path).is_file()
    assert "data:image/png;base64," in (out / "report.html").read_text()
    dest = tmp_path / "copy"
    export(demo, out, dest)
    shutil.rmtree(demo)
    verify(dest, load(dest / "job.json")["files"])
    st = Usd.Stage.Open(str(dest / "scene.usda"))
    assert st.GetPrimAtPath("/World/Lights/softbox").GetAttribute("inputs:intensity").Get() == 3744
    assert not (dest / "references").exists()


def test_reject_and_fallback(demo):
    # A deliberately changed holdout in an isolated test copy.
    (demo / "import.json").unlink()
    shutil.copyfile(demo / "frames/base/inspection/02.png", demo / "references/check.png")
    out = demo / "decision"
    r = tune(demo, out)
    assert not r["accepted"] and r["variant"] == "soft"
    f = load(out / "profile.json")
    assert f["variant"] == "base" and f["settings"]["inspection"]["film_ev"] == 0
    export(demo, out, demo / "replay")
    st = Usd.Stage.Open(str(demo / "replay/scene.usda"))
    assert st.GetPrimAtPath("/World/Lights/softbox").GetAttribute("inputs:intensity").Get() == 5200


@pytest.mark.parametrize(
    "file",
    ["bundle/scene.usda", "project.json", "references/check.png", "frames/base/inspection/02.png"],
)
def test_evidence_tamper(demo, file):
    with (demo / file).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        inputs(demo)


def test_fit_only_and_duplicate_rejected(demo):
    (demo / "import.json").unlink()
    check = demo / "references/check.png"
    check.unlink()
    prop = propose(demo)
    shutil.copyfile(demo / "references/fit.png", check)
    with pytest.raises(ValueError, match="independent"):
        validate_choice(demo, prop)


def test_paired():
    a, b = [paired.load(EXAMPLES / "matched" / f) for f in ("route01.csv", "mount02.csv")]
    rows = paired.compare(a, b, "lower")
    metrics = [i for i in rows if i["metric"] == "max_3d_mm"]
    assert sum(i["baseline"]["pass"] for i in metrics) == 21
    assert sum(i["candidate"]["pass"] for i in metrics) == 24
    assert sum(i["candidate"]["refused"] for i in metrics) == 16
    first = next(iter(b))
    b[first] = ("a" * 64, *b[first][1:])
    with pytest.raises(ValueError, match="unmatched"):
        paired.compare(a, b, "lower")
    del b[first]
    with pytest.raises(ValueError, match="different"):
        paired.compare(a, b, "lower")


def test_projection_threshold(tmp_path):
    root = tmp_path / "proj"
    init(root)
    p = root / "project.json"
    cfg = load(p)
    view = cfg["views"]["inspection"]
    view.update(
        check_pixels=[[0, 0, 0, 400, 300], [0.082, 0, 0, 484, 300], [0, 0.082, 0, 400, 216]],
        max_px=0.5,
    )
    dump(p, cfg)
    job = build(root, root / "bundle")
    assert job["projection"]["inspection"]["rms_px"] < 1e-4
    view["check_pixels"][0][-1] += 5
    dump(p, cfg)
    with pytest.raises(ValueError, match="reprojection error"):
        build(root, root / "misaligned")
    assert not (root / "misaligned").exists()


def test_nonportable_reference(tmp_path):
    from twinrsi.build import check_assets

    (tmp_path / "scene.usda").write_text("#usda 1.0\n( subLayers = [@missing.usda@] )\n")
    with pytest.raises(ValueError, match="nonportable"):
        check_assets(tmp_path)
