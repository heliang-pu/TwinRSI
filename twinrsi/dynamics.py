"""Offline nonlinear FIR system identification. Same-index encoder observations are labels only."""

from pathlib import Path
import numpy as np
from .common import load, dump, sha, verify, require


def dataset(root, splits=("fit", "validation", "test")):
    cfg = load(root / "manifest.json")
    spec = cfg["settings"]
    require(
        cfg["units"] == "rad"
        and all(np.isfinite(spec[k]) and spec[k] > 0 for k in ("hz", "interp_hz", "speed_percent")),
        "invalid sampling profile",
    )
    groups = {k: [] for k in splits}
    seen = set()
    for row in cfg["episodes"]:
        fn = row["file"]
        verify(root, {fn: row["sha256"]})
        with np.load(root / fn, allow_pickle=False) as a:
            t, u, q = [np.asarray(a[k], float) for k in ("t", "command", "actual")]
        require(
            t.ndim == 1
            and len(t) > 6
            and u.shape == q.shape == (len(t), len(cfg["channels"]))
            and all(np.isfinite(v).all() for v in (t, u, q)),
            "malformed trajectory",
        )
        require(
            np.all(np.abs(np.diff(t) * spec["hz"] - 1) < 0.4) and row.get("settings", spec) == spec,
            "profile mismatch or sample gap",
        )
        import hashlib

        key = hashlib.sha256(u.tobytes()).hexdigest()
        require(key not in seen, "repeated command trace")
        seen.add(key)
        require(row["split"] in groups, "unexpected split " + str(row["split"]))
        groups[row["split"]].append((fn, t, u, q))
    require(all(groups.values()), "need disjoint " + ", ".join(splits) + " traces")
    return cfg, groups


def features(u, t, hz, depth):
    # Causal displacement history. Zero motion before the start of each log.
    d = np.rad2deg(np.diff(u, axis=0, prepend=u[:1]))
    dt = np.diff(t, prepend=t[0] - 1 / hz) * hz
    terms = [np.ones_like(d)]
    for j in range(depth):
        idx = np.maximum(0, np.arange(len(d)) - j)
        x = d[idx]
        terms.extend(
            [x, np.tanh(x / 0.15), x * np.clip(np.abs(x), 0, 6) / 3, x * (dt[idx, None] - 1)]
        )
    return np.stack(terms, -1)


def fit(train, cfg, depth):
    X = np.concatenate([features(u, t, cfg["settings"]["hz"], depth) for _, t, u, q in train])
    Y = np.concatenate([np.rad2deg(u - q) for _, t, u, q in train])
    weights = []
    for i in range(Y.shape[1]):
        x, y = X[:, i], Y[:, i]
        require(np.ptp(x[:, 1]) > 0.02, "insufficient excitation " + cfg["channels"][i])
        w = np.ones(len(y))
        for _ in range(5):
            z = x.T * w
            beta = np.linalg.solve(z @ x + 0.05 * np.eye(x.shape[1]), z @ y)
            w = 1 / np.maximum(1, np.abs(y - x @ beta) / 0.15)
        weights.append(beta.tolist())
    return dict(
        settings=cfg["settings"],
        channels=cfg["channels"],
        history=depth,
        coefficients_deg=weights,
        simulation_only=True,
        physical_authorization=False,
    )


def predict(model, u, t, settings):
    require(
        model["simulation_only"]
        and not model["physical_authorization"]
        and model["settings"] == settings,
        "invalid response model/profile",
    )
    require(
        u.shape == (len(t), len(model["channels"]))
        and np.isfinite(u).all()
        and np.all(np.abs(np.diff(t) * settings["hz"] - 1) < 0.4),
        "bad input trace",
    )
    x = features(u, t, settings["hz"], model["history"])
    lag = np.einsum("ijk,jk->ij", x, np.asarray(model["coefficients_deg"]))
    return u - np.deg2rad(lag)


def stats(d):
    d = np.abs(np.asarray(d))
    return dict(
        mean_deg=float(np.mean(d)),
        median_deg=float(np.median(d)),
        p95_deg=float(np.percentile(d, 95)),
        max_deg=float(np.max(d)),
    )


def evaluate(model, group, cfg):
    errors = []
    episodes = {}
    for file, t, u, q in group:
        pred = predict(model, u, t, cfg["settings"]) if model else u
        e = np.rad2deg(pred - q)
        episodes[file] = stats(e)
        errors.append(e)
    E = np.vstack(errors)
    worst = np.unravel_index(abs(E).argmax(), E.shape)
    return dict(
        **stats(E),
        frames=len(E),
        samples=E.size,
        episodes=episodes,
        worst_channel=cfg["channels"][worst[1]],
        per_joint={k: stats(v) for k, v in zip(cfg["channels"], E.T)},
    )


def identify(root, out):
    cfg, splits = dataset(root)
    out.mkdir(parents=True, exist_ok=False)
    candidates = [fit(splits["fit"], cfg, k) for k in (1, 2, 3, 4)]
    scores = [evaluate(c, splits["validation"], cfg)["p95_deg"] for c in candidates]
    best = candidates[int(np.argmin(scores))]
    dump(out / "candidate.json", best)
    summary = dict(
        manifest_sha256=sha(root / "manifest.json"),
        model_sha256=sha(out / "candidate.json"),
        depth_validation_p95_deg=scores,
        history=best["history"],
        settings=cfg["settings"],
        simulation_only=True,
        physical_authorization=False,
    )
    for key in ("validation", "test"):
        group = splits[key]
        a = evaluate(None, group, cfg)
        b = evaluate(best, group, cfg)
        summary[key] = dict(
            baseline=a,
            candidate=b,
            improved=b["p95_deg"] < a["p95_deg"] and b["mean_deg"] < a["mean_deg"],
        )
        print(key, len(group), b["frames"], a["p95_deg"], b["p95_deg"])
    summary["accepted"] = all(summary[k]["improved"] for k in ("validation", "test"))
    dump(out / "result.json", summary)
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    identify(a.root, a.out)
