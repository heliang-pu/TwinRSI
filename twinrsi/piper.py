"""PiPER adapter. Import only the registered USD, its textures and reference views."""

import shutil
from pathlib import Path
from .common import load, dump, require, verify, sha


def import_station(bench, captures, dest):
    bench = bench.resolve()
    run = bench / "outputs/narcissus/isaac/refinement/magnifica/pen12/field_official"
    report = load(run / "published.json")
    require(
        report["simulated_only"] and not report["physical_authorization"],
        "expected offline archive",
    )
    usd = bench / "usd/magnifica.usdc"
    require(report["scene"]["sha256"] == sha(usd), "scene and published report disagree")
    verify(bench, {i["path"]: i["sha256"] for i in report["inputs"]})
    from pxr import Sdf, UsdUtils

    source = Sdf.Layer.OpenAsAnonymous(str(usd))
    dependencies = []

    def collect(name):
        if not name.endswith(".mdl"):
            p = (usd.parent / name).resolve()
            require(p.is_relative_to(usd.parent) and p.is_file(), name)
            dependencies.append(p)
        return name

    UsdUtils.ModifyAssetPaths(source, collect)
    sensors = {}
    copies = {}
    for name, roi in {"cam_high": [244, 0, 540, 243], "cam_low": [220, 0, 578, 375]}.items():
        v = {"path": "/World/StationLens/" + name, "size": [640, 480], "roi": roi}
        for purpose, key in [("fit", "scene_042737"), ("check", "scene_043723")]:
            img = captures / key / (name + ".png")
            require(img.is_file(), str(img))
            v[purpose] = "references/" + key + "/" + img.name
            copies[v[purpose]] = img
        sensors[name] = v
    for p in [usd, *dependencies]:
        copies["assets/" + p.relative_to(usd.parent).as_posix()] = p
    cfg = dict(
        schema=1,
        name="PiPER · Magnifica Start",
        base="magnifica.usdc",
        views=sensors,
        variants={
            "base": {},
            "less_warm": {"/World/lights/warm_side": 0.65},
            "more_fill": {"/World/lights/cool_side": 1.4},
        },
        exposures=[i / 10 for i in range(-6, 7)],
        steps=[0.4, 0.2, 0.1],
        min_gain=0.25,
        notes="Fixed cameras. Board and spare cup moved on the left in the check frame. Both crops cover the machine. Historical captures, not an unseen deployment.",
    )
    dest.mkdir(parents=True, exist_ok=False)
    for rel, src in copies.items():
        f = dest / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, f)
    dump(dest / "project.json", cfg)
    dump(
        dest / "import.json",
        dict(
            inputs={p: sha(dest / p) for p in copies},
            source_scene=report["scene"],
            simulation_only=True,
        ),
    )
