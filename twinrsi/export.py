"""Repackage just the accepted scene (or baseline) for a clean Isaac process."""

import shutil
import tempfile
from pathlib import Path
from .common import load, dump, require, sha, verify
from .optimize import inputs, validate_choice


def export(root, decision, dest):
    from pxr import Sdf, Usd

    cfg, frames = inputs(root)
    job = load(root / "bundle/job.json")
    f = load(decision / "profile.json")
    result = load(decision / "result.json")
    prop = load(decision / "proposal.json")
    require(sha(decision / "proposal.json") == result["proposal_sha256"], "changed proposal")
    checked = validate_choice(root, prop)
    require(all(result[k] == v for k, v in checked.items()), "changed decision")
    require(
        f["source_job_sha256"] == frames["job_sha256"]
        and f["scene_sha256"] == sha(decision / "scene.usda"),
        "unmatched USD",
    )
    label = checked["variant"] if checked["accepted"] else "base"
    ev = {n: row["ev"] if checked["accepted"] else 0.0 for n, row in checked["views"].items()}
    require(
        label == f["variant"]
        and f["iso"] == frames["iso"]
        and ev == {n: v["film_ev"] for n, v in f["settings"].items()},
        "unmatched settings",
    )
    dest = dest.resolve()
    require(
        not dest.exists() and not dest.is_relative_to(root / "bundle"),
        "choose a new output path outside the input bundle",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        d = Path(temp) / "data"
        src = d / "source"
        for path in job["files"]:
            (src / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "bundle" / path, src / path)
        verify(src, job["files"])
        layer = Sdf.Layer.OpenAsAnonymous(str(decision / "scene.usda"))
        layer.subLayerPaths = ["./source/scene.usda"]
        layer.Export(str(d / "scene.usda"))
        stage = Usd.Stage.Open(str(d / "scene.usda"))
        require(
            all(stage.GetPrimAtPath(v["path"]) for v in job["views"].values()),
            "incomplete composition",
        )
        files = {"source/" + k: v for k, v in job["files"].items()}
        files["scene.usda"] = sha(d / "scene.usda")
        dump(
            d / "job.json",
            dict(
                schema=1,
                files=files,
                views=job["views"],
                variants={label: {}},
                exposures=sorted(set(ev.values())),
                ev_by_view=ev,
                iso=f["iso"],
                source_job_sha256=frames["job_sha256"],
                simulation_only=True,
            ),
        )
        d.rename(dest)


def recheck(root, decision, dest):
    """Return replay drift separately from the difference to reference images."""
    from .optimize import rgb, distance

    cfg, source = inputs(root)
    f = load(decision / "profile.json")
    result = load(decision / "result.json")
    folder = dest / "frames"
    job = load(dest / "job.json")
    replay = load(folder / "render.json")
    verify(dest, job["files"])
    require(
        replay["job_sha256"] == sha(dest / "job.json")
        and job["source_job_sha256"] == source["job_sha256"] == f["source_job_sha256"],
        "replay source mismatch",
    )
    require(
        replay["iso"] == source["iso"]
        and replay["renderer"] == source["renderer"]
        and replay["spp"] == source["spp"],
        "renderer mismatch",
    )
    verify(folder, replay["images"])
    require(len(replay["images"]) == len(cfg["views"]), "replay view count")
    output = {}
    for name, view in cfg["views"].items():
        index = job["exposures"].index(f["settings"][name]["film_ev"])
        key = f"{f['variant']}/{name}/{index:02d}.png"
        require(key in replay["images"], "missing replay view")
        record = result["views"][name]
        require(sha(root / view["check"]) == record["check_sha256"], "validation image changed")
        original = root / "frames" / record["candidate_file" if result["accepted"] else "base_file"]
        measured = rgb(folder / key, view)
        output[name] = dict(
            replay_drift=distance(measured, rgb(original, view)),
            vs_reference=distance(measured, rgb(root / view["check"], view)),
        )
    return dict(views=output, physical_authorization=False)
