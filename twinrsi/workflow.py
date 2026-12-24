"""Recheck archived evidence, or run new isolated Isaac jobs with --fresh."""

import argparse
import os
import subprocess
from pathlib import Path
from . import agent, asset, cloud, contact, decision, dynamics, physics, servo, station
from . import providers
from .common import close, dump, require, load, sha, verify


def check_stability(folder, lab):
    import numpy as np

    meta = load(folder / "asset.json")
    result = load(lab / "stability.json")
    require(
        result["station"]
        and result["metadata_sha256"] == sha(folder / "asset.json")
        and result["asset_sha256"] == sha(folder / "asset.usda") == meta["usd_sha256"]
        and result["usd_sha256"] == sha(folder / "station.usda") == meta["station_overlay_sha256"],
        "mismatched asset or trial",
    )
    with np.load(lab / "motion.npz", allow_pickle=False) as a:
        t, cup, probe = a["t"], a["cup"], a["probe"]
    require(
        cup.shape == probe.shape == (len(t), 3)
        and len(t) == result["steps"]
        and len(t) >= 100
        and np.allclose(np.diff(t), 1 / result["hz"])
        and np.isfinite(cup).all()
        and np.isfinite(probe).all(),
        "bad motion log",
    )
    g = meta["geometry"]
    dz = probe[:, 2] - cup[:, 2]
    xy = np.linalg.norm(probe[:, :2] - cup[:, :2], axis=1)
    base = meta["assumptions"]["base_mm"] * 0.001
    ok = (
        dz[0] > g["height_m"] + 0.007
        and abs(dz[-1] - 0.007 - base) < 0.0015
        and np.min(dz) > 0.007 + base - 0.002
        and abs(cup[-1, 2] - g["support_z_m"]) < 0.001
        and xy[-1] + 0.007 < g.get("foot_m", g["radius_m"]) - meta["assumptions"]["wall_mm"] * 0.001
        and np.ptp(dz[-25:]) < 0.0005
        and np.linalg.norm(cup[-1, :2] - g["xy_m"]) < 0.004
    )
    return dict(
        passed=bool(ok and result["accepted"]),
        motion_sha256=sha(lab / "motion.npz"),
        measurements_sha256=sha(lab / "measurements.json"),
        **result,
    )


def gpu(module, argv, evidence):
    exe = os.environ.get("ISAAC_PYTHON")
    require(exe and Path(exe).is_file(), "set ISAAC_PYTHON to the Isaac 5.1 interpreter")
    env = dict(
        os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONNOUSERSITE="1"
    )
    for key in providers.KEYS.values():
        env.pop(key, None)
    subprocess.run([exe, "-m", "twinrsi." + module, *map(str, argv)], env=env, check=True)
    require(evidence.is_file(), "worker exited without " + str(evidence))


def run(spec, out, fresh=False, *, override=None):
    cfg = load(spec)
    require(fresh or override is None, "model override requires --fresh")
    provider, model_id = override or (cfg.get("provider", "ollama"), cfg.get("model"))
    generator = providers.check(provider, model_id, live=fresh)

    def path(key, source=cfg):
        return (spec.resolve().parent / source[key]).resolve()

    out = out.resolve()
    root = path("station")
    traces = path("traces")
    masks = path("masks")
    recipe = path("recipe")
    geometry = path("geometry")
    opened = [(spec.resolve().parent / batch).resolve() for batch in cfg.get("opened", [])]
    required = [
        *(batch / "manifest.json" for batch in opened),
        root / "bundle/job.json",
        root / "frames/render.json",
        masks / "vision.json",
        geometry / "vision.json",
        traces / "manifest.json",
        recipe,
    ]
    if not fresh:
        archive = cfg["archive"]
        saved, package, lab, codes, trials, phys = [
            path(k, archive) for k in ["asset", "package", "lab", "agent", "inputs", "physics"]
        ]
        required.extend(
            [
                saved / "asset.json",
                package / "job.json",
                package / "frames/render.json",
                lab / "stability.json",
                lab / "motion.npz",
                lab / "measurements.json",
                codes / "result.json",
                trials / "audit.json",
                phys / "result.json",
            ]
        )
    for p in required:
        require(p.is_file(), f"missing {p}")
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        simulation_only=True,
        physical_authorization=False,
        mode="fresh" if fresh else "archive",
        generator=generator,
        input_sha256={str(p): sha(p) for p in [spec, *required]},
    )

    def record(key, value):
        result[key] = value
        dump(out / "progress.json", result)
        print("completed", key, flush=True)

    record("cloud", cloud.run(geometry, root, out / "cloud", masks))
    model = asset.build(out / "cloud", recipe, out / "asset", root, masks)
    record("geometry", model["geometry"])
    if fresh:
        saved, package, lab, codes, phys = [
            out / k for k in ("asset", "package", "lab", "agent", "physics")
        ]
        station.package(root, saved, package)
        gpu("lab", [saved, lab, "--station"], lab / "stability.json")
        gpu(
            "isaac",
            [package, package / "frames", "--spp", str(load(root / "frames/render.json")["spp"])],
            package / "frames/render.json",
        )
    else:
        # Rebuild the portable USD and compare the composed layers, independent of their directory.
        from pxr import Sdf

        for folder in (out / "asset", saved):
            require(sha(folder / "asset.usda") == model["usd_sha256"], "geometry changed")
        require(load(saved / "asset.json")["config_sha256"] == sha(recipe), "recipe changed")

        def normalize(layer):
            copy = Sdf.Layer.OpenAsAnonymous(str(layer))
            require(len(copy.subLayerPaths) == 2, "missing source USD")
            copy.subLayerPaths = ["./asset.usda", "./source/scene.usda"]
            return copy.ExportToString()

        require(
            normalize(saved / "station.usda")
            == normalize(out / "asset/station.usda")
            == normalize(package / "scene.usda"),
            "overlay changed",
        )
    require(
        sha(package / "asset.usda") == model["usd_sha256"]
        and load(package / "job.json")["asset_sha256"] == sha(saved / "asset.json"),
        "wrong packaged vessel",
    )
    record("stability", check_stability(saved, lab))
    record("appearance", station.compare(root, package, package / "frames"))
    record("contact", contact.identify(lab / "measurements.json", out / "contact"))
    if "camera_review" in cfg:
        camera = path("camera_review")
        info = load(camera / "result.json")
        require(
            info["dataset_sha256"] == sha(camera.parent / "dataset.json"), "camera data changed"
        )
        record(
            "previous_camera_review",
            dict(
                selected="candidate" if info["accepted"] else "existing",
                sha256=sha(camera / "result.json"),
            ),
        )
    identification = dynamics.identify(traces, out / "id")
    record("response", identification)
    require(identification["accepted"], "response fit rejected, no strategy search")
    record("servo", servo.identify(traces, out / "servo", opened))
    require(result["servo"]["accepted"], "servo predicts the encoder no better than the command does")
    if fresh:
        agent.evolve(traces, out / "id", codes, rounds=3, provider=provider, model_id=model_id)
    strategy = load(codes / "result.json")
    require(
        (not fresh or strategy["plant_sha256"] == identification["model_sha256"])
        and strategy["manifest_sha256"] == sha(traces / "manifest.json")
        and strategy["generator"] == generator
        and strategy.get("provider", "ollama" if model_id else "bounded_search")
        == (provider if model_id else "bounded_search"),
        "different model or identification",
    )
    conf, splits = dynamics.dataset(traces)
    plant = load(out / "id/candidate.json")
    for key in ["validation", "test"]:
        old, new = [agent.score(p, splits[key], plant, conf) for p in ([], strategy["edits"])]
        require(
            agent.better(old, new) == strategy[key]["improved"]
            and close(old, strategy[key]["baseline"])
            and close(new, strategy[key]["candidate"]),
            "response audit disagrees",
        )
    physics.prepare(traces, codes, out / "test", out / "servo", cfg.get("absent"))
    if fresh:
        trials = out / "test"
        gpu("physics", ["run", root / "bundle", trials, phys], phys / "result.json")
    else:
        physics.same_inputs(out / "test", trials)
    record(
        "strategy",
        decision.decide(root / "bundle", codes, trials, phys, out / "decision.json", traces),
    )
    result["station_selected"] = (
        "candidate"
        if result["appearance"]["accepted"] and result["stability"]["passed"]
        else "existing"
    )
    result["policy_selected"] = result["strategy"]["selected"]
    from .summary import page

    page(out, root, package / "frames", result)
    dump(out / "result.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="run new Isaac trials and policy search instead of reading archived GPU evidence",
    )
    providers.add_options(p)
    a = p.parse_args()
    try:
        result = run(a.spec, a.out, a.fresh, override=providers.override(a))
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))
    print(result["station_selected"], result["policy_selected"], result["strategy"]["verdict"])
