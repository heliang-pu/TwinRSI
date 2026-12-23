"""Compare scene fits or full trials on identical inputs. CSV only, no external services."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

FIELDS = ("split", "case", "seed", "input_sha256", "outcome", "metric", "unit", "value")
OUTCOMES = {"pass", "failed", "refused"}


def load(path):
    data = {}
    identity = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if (
            not rows.fieldnames
            or set(rows.fieldnames) != set(FIELDS)
            or len(rows.fieldnames) != len(FIELDS)
        ):
            raise ValueError("expected CSV columns " + ",".join(FIELDS))
        for i, r in enumerate(rows, 2):
            if (
                None in r
                or r.get("value") is None
                or any(r[k] is None or not r[k].strip() for k in FIELDS[:-1])
            ):
                raise ValueError(f"missing key or malformed row {i}")
            key = tuple(r[k] for k in ["split", "case", "seed", "metric", "unit"])
            s = r["outcome"]
            h = r["input_sha256"]
            if key in data or s not in OUTCOMES or len(h) != 64 or set(h) - set("0123456789abcdef"):
                raise ValueError(f"duplicate, digest or outcome at row {i}")
            value = float(r["value"]) if r["value"].strip() else None
            if (value is not None and not math.isfinite(value)) or (s == "pass" and value is None):
                raise ValueError(f"invalid measurement at row {i}")
            if identity.setdefault(key[:3], (h, s)) != (h, s):
                raise ValueError(f"inconsistent input or trial outcome across metrics at row {i}")
            data[key] = (h, s, value)
    if not data:
        raise ValueError("empty test set")
    return data


def summary(a):
    if not a:
        return None
    a = sorted(a)
    i = (len(a) - 1) * 0.95
    k = math.floor(i)
    return {
        "n": len(a),
        "mean": statistics.fmean(a),
        "median": statistics.median(a),
        "p95": a[k] + (a[math.ceil(i)] - a[k]) * (i - k),
        "min": min(a),
        "max": max(a),
    }


def compare(a, b, goal, only_case=None):
    if a.keys() != b.keys():
        raise ValueError("different run sets, metrics or units; keep refused and failed trials")
    groups = {}
    for key in sorted(a):
        split, case, seed, metric, unit = key
        if a[key][0] != b[key][0]:
            raise ValueError("unmatched inputs for " + str(key))
        if only_case is None or case == only_case:
            groups.setdefault((split, metric, unit), []).append(key)
    if not groups:
        raise ValueError("no matched trials in requested case")
    out = []
    for (split, metric, unit), keys in groups.items():
        common = [k for k in keys if a[k][1] == b[k][1] == "pass"]
        delta = [b[k][2] - a[k][2] for k in common]
        direction = 1 if goal == "lower" else -1
        worse = [(d * direction, k) for k, d in zip(common, delta) if d * direction > 0]

        def counts(m):
            return {s: sum(m[k][1] == s for k in keys) for s in sorted(OUTCOMES)}

        def lost(x, y):
            return [
                dict(case=k[1], seed=k[2], baseline=a[k][1], candidate=b[k][1])
                for k in keys
                if x[k][1] == "pass" and y[k][1] != "pass"
            ]

        out.append(
            dict(
                split=split,
                metric=metric,
                unit=unit,
                total=len(keys),
                baseline=counts(a),
                candidate=counts(b),
                lost_passes=lost(a, b),
                new_passes=lost(b, a),
                common_passes=len(common),
                baseline_values=summary([a[k][2] for k in common]),
                candidate_values=summary([b[k][2] for k in common]),
                candidate_minus_baseline=summary(delta),
                improved=sum(d * direction < 0 for d in delta),
                worsened=len(worse),
                worst_regression=(
                    dict(case=max(worse)[1][1], seed=max(worse)[1][2], amount=max(worse)[0])
                    if worse
                    else None
                ),
            )
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument(
        "--goal",
        choices=["lower", "higher"],
        required=True,
        help="Use metrics with one direction per invocation",
    )
    p.add_argument(
        "--case", help="restrict summary to an exact case after matching the full ledgers"
    )
    args = p.parse_args()
    try:
        hashes = [
            hashlib.sha256(k.read_bytes()).hexdigest() for k in (args.baseline, args.candidate)
        ]
        rows = compare(load(args.baseline), load(args.candidate), args.goal, args.case)
        print(
            json.dumps(
                dict(
                    sha256=hashes,
                    goal=args.goal,
                    case=args.case,
                    groups=rows,
                    physical_authorization=False,
                ),
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
            )
        )
    except (ValueError, OSError, csv.Error) as exc:
        print("Cannot pair records", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
