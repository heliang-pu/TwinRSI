"""Bounded offline improvement loop with a frozen choice and separate validation."""

import os
import numpy as np
from PIL import Image

from .common import require, load, dump, verify, sha
from .build import validate


def inputs(root):
    config = load(root / "project.json")
    validate(config)
    for view in config["views"].values():
        for k in ("fit", "check"):
            require(
                (root / view[k]).resolve().is_relative_to(root.resolve() / "references"),
                "invalid reference",
            )
    if (root / "import.json").exists():
        verify(root, load(root / "import.json")["inputs"])
    job = load(root / "bundle/job.json")
    frames = load(root / "frames/render.json")
    expected_views = {k: dict(path=v["path"], size=v["size"]) for k, v in config["views"].items()}
    require(
        job["views"] == expected_views
        and job["variants"] == config["variants"]
        and job["exposures"] == config["exposures"],
        "render plan changed",
    )
    require("scene.usda" in job["files"], "scene digest missing")
    require(job["config_sha256"] == sha(root / "project.json"), "config changed after build")
    require(
        frames["job_sha256"] == sha(root / "bundle/job.json")
        and frames["renderer"] == "PathTracing",
        "unmatched simulation",
    )
    expected = {
        key(v, n, i)
        for n in config["views"]
        for v in config["variants"]
        for i in range(len(config["exposures"]))
    }
    require(set(frames["images"]) == expected, "incomplete render set")
    verify(root / "bundle", job["files"])
    verify(root / "frames", frames["images"])
    return config, frames


def key(v, n, i):
    return f"{v}/{n}/{i:02d}.png"


def rgb(path, view):
    with Image.open(path) as img:
        require(list(img.size) == view["size"], "resolution mismatch " + str(path))
        w, h = img.size
        return np.array(img.convert("RGB").crop(view.get("roi", (0, 0, w, h))), dtype=np.float32)


def distance(x, y):
    require(x.shape == y.shape and x.ndim == 3 and min(x.shape[:2]) >= 2, "invalid image pair")
    diff = np.abs(x - y)
    # Compare horizontal and vertical luma derivatives separately from brightness error.
    gray = (x - y) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return dict(
        mae=float(diff.mean()),
        p95=float(np.percentile(diff, 95)),
        gradient=float(sum(np.abs(np.diff(gray, axis=k)).mean() for k in (0, 1)) * 0.5),
    )


def search(exposures, steps, evaluate):
    # The incumbent generates the centre for the next, finer neighbourhood.
    table = {round(float(x), 6): i for i, x in enumerate(exposures)}
    require(len(table) == len(exposures), "EV spacing too small")
    log = []
    cache = {}
    current = 0.0
    for step in [0.0, *steps]:
        options = [current]
        for d in (-step, step):
            ev = round(current + d, 6)
            if ev in table and ev not in options:
                options.append(ev)
        for ev in options:
            if ev not in cache:
                cache[ev] = evaluate(table[ev])
        current = min(options, key=lambda ev: cache[ev]["mae"])
        log.append(
            dict(step=step, probes=[dict(ev=e, **cache[e]) for e in options], chosen=current)
        )
    return dict(index=table[current], ev=current, score=cache[current], rounds=log)


def propose(root):
    cfg, frames = inputs(root)
    fit = {n: rgb(root / v["fit"], v) for n, v in cfg["views"].items()}
    digests = {v["fit"]: sha(root / v["fit"]) for v in cfg["views"].values()}
    options = {}
    for variant in cfg["variants"]:
        per = {}
        for name, view in cfg["views"].items():

            def evaluate(i):
                return distance(fit[name], rgb(root / "frames" / key(variant, name, i), view))

            per[name] = search(cfg["exposures"], cfg["steps"], evaluate)
        options[variant] = dict(
            mean_mae=sum(row["score"]["mae"] for row in per.values()) / len(per), views=per
        )
    winner = min(options, key=lambda k: options[k]["mean_mae"])
    return dict(
        variant=winner,
        options=options,
        fit=digests,
        render_sha256=sha(root / "frames/render.json"),
        config_sha256=sha(root / "project.json"),
    )


def decide(rows, min_gain):
    # Accept a visual profile only with a net gain and no single-camera MAE regression.
    require(rows and min_gain >= 0, "empty evaluation or invalid gain")
    delta = [r["baseline"]["mae"] - r["candidate"]["mae"] for r in rows.values()]
    gain = sum(delta) / len(delta)
    reasons = []
    if gain <= 0 or gain < min_gain:
        reasons.append("insufficient_mean_gain")
    reasons += [f"{name}:mae_regression" for name, x in zip(rows, delta) if x < 0]
    return dict(accepted=not reasons, mean_gain=gain, reasons=reasons)


def validate_choice(root, proposal):
    cfg, frames = inputs(root)
    require(
        sha(root / "frames/render.json") == proposal["render_sha256"]
        and sha(root / "project.json") == proposal["config_sha256"],
        "evidence changed",
    )
    verify(root, proposal["fit"])
    selected = proposal["variant"]
    choice = proposal["options"][selected]
    rows = {}
    refs = set(proposal["fit"].values())
    for n, v in cfg["views"].items():
        digest = sha(root / v["check"])
        require(digest not in refs, "fit and check must be independent captures")
        truth = rgb(root / v["check"], v)
        require(
            not np.array_equal(truth, rgb(root / v["fit"], v)), "identical fit and check pixels"
        )
        i = choice["views"][n]["index"]
        zero = cfg["exposures"].index(0)
        a = key("base", n, zero)
        b = key(selected, n, i)
        rows[n] = dict(
            check_sha256=digest,
            base_file=a,
            candidate_file=b,
            ev=cfg["exposures"][i],
            baseline=distance(truth, rgb(root / "frames" / a, v)),
            candidate=distance(truth, rgb(root / "frames" / b, v)),
        )
    return dict(views=rows, variant=selected, **decide(rows, cfg["min_gain"]))


def profile(root, out, cfg, result):
    from pxr import Usd, UsdGeom

    dest = out / "scene.usda"
    src = root / "bundle/scene.usda"
    st = Usd.Stage.CreateNew(str(dest))
    st.GetRootLayer().subLayerPaths = [os.path.relpath(src, out)]
    UsdGeom.SetStageMetersPerUnit(st, 1)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    name = result["variant"] if result["accepted"] else "base"
    for path, scale in cfg["variants"][name].items():
        a = st.GetPrimAtPath(path).GetAttribute("inputs:intensity")
        a.Set(float(a.Get() * scale))
    st.GetRootLayer().Save()
    dump(
        out / "profile.json",
        dict(
            scene_sha256=sha(dest),
            source_job_sha256=sha(root / "bundle/job.json"),
            iso=load(root / "frames/render.json")["iso"],
            variant=name,
            scene="scene.usda",
            settings={
                k: dict(
                    path=cfg["views"][k]["path"],
                    size=cfg["views"][k]["size"],
                    film_ev=row["ev"] if result["accepted"] else 0.0,
                )
                for k, row in result["views"].items()
            },
            physical_authorization=False,
        ),
    )


def tune(root, out):
    root = root.resolve()
    out = out.resolve()
    proposal = propose(root)
    # Commit fit data and search trace before accessing any check frames.
    out.mkdir(parents=True, exist_ok=False)
    freeze = out / "proposal.json"
    dump(freeze, proposal)
    digest = sha(freeze)
    result = validate_choice(root, load(freeze))
    require(sha(freeze) == digest, "proposal changed during validation")
    cfg = load(root / "project.json")
    result.update(proposal_sha256=digest, simulation_only=True, physical_authorization=False)
    profile(root, out, cfg, result)
    dump(out / "result.json", result)
    from .report import render

    render(root, out, cfg, result)
    return result
