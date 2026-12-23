"""Create a portable Isaac render bundle and compare a candidate to fixed reference frames."""

import shutil
from pathlib import Path
from .common import load, require, sha, verify, dump


def package(root, asset, out):
    from pxr import Sdf

    info = load(asset / "asset.json")
    job = load(root / "bundle/job.json")
    verify(root / "bundle", job["files"])
    require(
        info["anchor"]["station_sha256"] == sha(root / "bundle/job.json")
        and job["config_sha256"] == sha(root / "project.json"),
        "wrong source station",
    )
    verify(
        asset, {"station.usda": info["station_overlay_sha256"], "asset.usda": info["usd_sha256"]}
    )
    out.mkdir(parents=True, exist_ok=False)
    for path in job["files"]:
        dest = out / "source" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "bundle" / path, dest)
    shutil.copyfile(asset / "asset.usda", out / "asset.usda")
    stage = Sdf.Layer.OpenAsAnonymous(str(asset / "station.usda"))
    stage.subLayerPaths = ["./asset.usda", "./source/scene.usda"]
    stage.Export(str(out / "scene.usda"))
    files = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*") if p.is_file()}
    dump(
        out / "job.json",
        dict(
            views=job["views"],
            files=files,
            exposures=[0.0],
            variants=dict(base={}),
            asset_sha256=sha(asset / "asset.json"),
            station_sha256=sha(root / "bundle/job.json"),
        ),
    )


def compare(root, bundle, frames):
    from .optimize import inputs, rgb, distance

    cfg, base = inputs(root)
    job = load(bundle / "job.json")
    render = load(frames / "render.json")
    verify(bundle, job["files"])
    verify(frames, render["images"])
    require(
        sha(bundle / "job.json") == render["job_sha256"]
        and job["station_sha256"] == sha(root / "bundle/job.json"),
        "wrong render job",
    )
    require(
        all(render[k] == base[k] for k in ("iso", "spp", "renderer", "engine")),
        "render settings differ",
    )
    i = cfg["exposures"].index(0.0)
    rows = {}
    for name, v in cfg["views"].items():
        ref = rgb(root / v["check"], v)
        old = distance(ref, rgb(root / "frames" / f"base/{name}/{i:02d}.png", v))
        new = distance(ref, rgb(frames / f"base/{name}/00.png", v))
        rows[name] = dict(check_sha256=sha(root / v["check"]), baseline=old, candidate=new)
    from .optimize import decide

    return dict(views=rows, **decide(rows, cfg["min_gain"]))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "asset", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    package(a.root, a.asset, a.out)
