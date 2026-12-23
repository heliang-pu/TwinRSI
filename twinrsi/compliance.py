"""Optional independent bench measurements. Never infer compliance from rigid-body rebound alone."""

import numpy as np
from .common import require


def estimate(records):
    ids = set()
    rows = {"fit": [], "check": []}
    for r in records:
        require(r["id"] not in ids and r["split"] in rows, "overlap or invalid split")
        ids.add(r["id"])
        x, v, f = [
            np.asarray(r[k], float)
            for k in ("compression_m", "compression_rate_m_s", "normal_force_n")
        ]
        require(
            x.ndim == 1
            and len(x) >= 3
            and f.shape == v.shape == x.shape
            and np.isfinite([x, v, f]).all()
            and min(x) > 0
            and min(f) > 0,
            "expected positive-contact SI samples",
        )
        rows[r["split"]].append((np.column_stack([x, v]), f))
    require(all(rows.values()), "independent force check required")
    A = np.vstack([x for x, y in rows["fit"]])
    b = np.concatenate([y for x, y in rows["fit"]])
    require(
        np.linalg.matrix_rank(A) == 2 and np.linalg.cond(A) < 1e6,
        "ambiguous compression and velocity",
    )
    k, d = np.linalg.lstsq(A, b, rcond=None)[0]
    require(k > 0 and d >= 0, "invalid stiffness or damping")
    residuals = np.concatenate([x @ [k, d] - y for x, y in rows["check"]])
    return dict(
        stiffness_n_m=float(k),
        damping_ns_m=float(d),
        heldout_force_mae_n=float(np.mean(abs(residuals))),
        heldout_samples=len(residuals),
    )


def static_interval(rows):
    # Paired increasing-load tests. The sensor measures both normal and tangential force.
    lower = []
    upper = []
    ids = set()
    for r in rows:
        require(r["id"] not in ids, "duplicate static test")
        ids.add(r["id"])
        n, p, q = [float(r[k]) for k in ("normal_n", "last_stick_n", "first_slip_n")]
        require(np.isfinite([n, p, q]).all() and n > 0 and 0 <= p < q, "unbracketed slip")
        lower.append(p / n)
        upper.append(q / n)
    require(
        len(ids) >= 2 and max(lower) < min(upper),
        "insufficient or inconsistent static friction data",
    )
    return [max(lower), min(upper)]
