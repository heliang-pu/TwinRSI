"""Identify a horizontal slider, a normal impact and a speed-defined slip threshold."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from .common import load, dump, require, sha


def read_trial(row, g):
    t = np.asarray(row["t_s"], float)
    v = np.asarray(row["v_m_s"], float)
    require(
        v.shape == t.shape
        and t.ndim == 1
        and len(t) >= 8
        and np.isfinite(t).all()
        and np.isfinite(v).all()
        and np.all(np.diff(t) > 0),
        "need synchronized finite velocity trace",
    )
    kind = row["kind"]
    if kind == "slide":
        f = float(row["force_n"])
        require(
            np.isfinite(f) and np.min(v) > 0.005, "need positive sliding and known signed force"
        )
        slope, b = np.polyfit(t, v, 1)
        return dict(
            force_n=f,
            accel=float(slope),
            residual_rms_m_s=float(np.sqrt(np.mean((v - t * slope - b) ** 2))),
        )
    if kind == "bounce":
        j = int(np.argmax(np.diff(v)))
        require(v[j] < -0.05, "no impact detected")
        if v[j + 1] < 0.01:
            return dict(
                unresolved=True, speed_before_m_s=float(-v[j]), reason="no resolved rebound"
            )
        # The velocity before impact is bracketed by adjacent free-fall samples.
        low = float(v[j + 1] / (-v[j] + g * (t[j + 1] - t[j])))
        high = float(-v[j + 1] / v[j])
        require(0 < low <= high <= 1.05, "invalid rebound")
        return dict(e_lo=low, e_hi=high, restitution=(low + high) / 2)
    require(
        kind == "ramp" and row["rate_n_s"] > 0 and np.isfinite(row["rate_n_s"]),
        "unknown trial or invalid force ramp",
    )

    def force_at(threshold):
        moving = np.flatnonzero(
            np.convolve((v >= threshold).astype(int), np.ones(3), mode="valid") == 3
        )
        require(len(moving) and moving[0] > 0, "slip threshold not bracketed")
        return float((t[moving[0]] - t[0]) * row["rate_n_s"])

    return dict(slip_force_n=force_at(0.005), slip_interval_n=[force_at(0.002), force_at(0.01)])


def fit(rows, g):
    slides = [r for k, r in rows if k == "slide"]
    drops = [r["restitution"] for k, r in rows if k == "bounce"]
    ramps = [r for k, r in rows if k == "ramp"]
    require(
        len(slides) >= 3 and len(drops) >= 2 and len(ramps) >= 2,
        "need >=3 slides, >=2 impacts, >=2 ramps",
    )
    x = np.array([r["force_n"] for r in slides])
    y = np.array([r["accel"] for r in slides])
    require(np.ptp(x) > 0.001 and len(np.unique(x)) >= 3, "insufficient force excitation")
    inv_mass, intercept = np.polyfit(x, y, 1)
    require(inv_mass > 0 and intercept <= 0, "nonphysical fit")
    mass = float(1 / inv_mass)
    mu = float(-intercept / g)
    slip = float(np.median([r["slip_force_n"] for r in ramps]))
    return dict(
        mass_kg=mass,
        mu_dynamic=mu,
        restitution=float(np.median(drops)),
        effective_slip_ratio=slip / (mass * g),
        slip_force_n=slip,
        slip_speed_m_s=0.005,
        mu_static=None,
    )


def identify(path, out):
    data = load(path)
    g = float(data["gravity"])
    require(
        data["origin"] in ("isaac_physx", "measured") and np.isfinite(g) and g > 0,
        "missing provenance or gravity",
    )
    if data["origin"] == "measured":
        require(
            data.get("object_id") and data.get("surface_id") and data.get("instrument"),
            "identify object, surface and instrument",
        )
    ids = set()
    traces = set()
    groups = {"fit": [], "check": []}
    for row in data["trials"]:
        key = hashlib.sha256(
            np.array([row["t_s"], row["v_m_s"]], dtype="<f8").tobytes()
        ).hexdigest()
        require(
            row["id"] not in ids and key not in traces and row["split"] in groups,
            "duplicate or invalid trial",
        )
        ids.add(row["id"])
        traces.add(key)
        groups[row["split"]].append(row)
    out.mkdir(parents=True, exist_ok=False)
    train = []
    refused = {}
    for r in groups["fit"]:
        obs = read_trial(r, g)
        if obs.get("unresolved"):
            refused[r["id"]] = obs
            continue
        train.append((r["kind"], obs))
    params = fit(train, g)
    dump(out / "proposal.json", dict(parameters=params, observations=train, input_sha256=sha(path)))
    test = {}
    for row in groups["check"]:
        obs = read_trial(row, g)
        if obs.get("unresolved"):
            refused[row["id"]] = obs
            continue
        if row["kind"] == "slide":
            key = "accel"
            pred = obs["force_n"] / params["mass_kg"] - g * params["mu_dynamic"]
        elif row["kind"] == "ramp":
            key = "slip_force_n"
            pred = params[key]
        else:
            key = "restitution"
            pred = params[key]
        test[row["id"]] = dict(
            metric=key,
            predicted=pred,
            observed=obs[key],
            absolute_error=abs(pred - obs[key]),
            observations=obs,
        )
    require(
        {r["metric"] for r in test.values()} == {"accel", "restitution", "slip_force_n"},
        "missing validation type",
    )
    errors = {
        k: max(v["absolute_error"] for v in test.values() if v["metric"] == k)
        for k in ("accel", "restitution", "slip_force_n")
    }
    result = dict(
        origin=data["origin"],
        refused=refused,
        total=len(ids),
        input_sha256=sha(path),
        fit_trials=len(train),
        check_trials=len(test),
        parameters=params,
        validation=test,
        worst_errors=errors,
        physical_authorization=False,
        automatic_material_update=False,
    )
    from .compliance import static_interval, estimate

    if "static_trials" in data:
        result["mu_static_interval"] = static_interval(data["static_trials"])
    if "compression_trials" in data:
        result["normal_contact"] = estimate(data["compression_trials"])
    dump(out / "result.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(identify(a.log, a.out)["parameters"])
