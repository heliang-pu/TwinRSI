"""Recompute the independent replay before selecting a policy in the offline workspace.

A replay that says worse where the real arm was than "the arm is where it was told to be" cannot judge a policy: the
verdict is then "inconclusive", not "rejected"."""

from pathlib import Path
import numpy as np
from .common import load, dump, sha, verify, require
from .dynamics import dataset, stats
from .agent import better


def trust(traces, replay):
    """The replayed baseline against the encoder of the same logs, next to the plain command as the predictor to beat."""
    _, splits = dataset(traces)
    errors = {"replay": [], "command": []}
    logs = {}
    for name, _, u, q in splits["test"]:
        with np.load(replay / ("baseline_" + name), allow_pickle=False) as a:
            require(np.array_equal(a["command"], u), "replay of another command")
            sim = a["actual"]
        for key, x in (("replay", sim), ("command", u)):
            errors[key].append(np.rad2deg(x - q))
            logs.setdefault(name, {})[key] = stats(errors[key][-1])
    total = {k: stats(np.vstack(v)) for k, v in errors.items()}
    trusted = all(
        r["replay"]["p95_deg"] < r["command"]["p95_deg"] and r["replay"]["mean_deg"] < r["command"]["mean_deg"]
        for r in (total, *logs.values())
    )
    return dict(trusted=trusted, **total, logs=logs)


def decide(bundle, agent, inputs, physx, out, traces):
    a = load(agent / "result.json")
    report = load(physx / "result.json")
    records = load(inputs / "audit.json")
    require("servo_sha256" in records, "replay made before the servo model: run it again")
    verify(inputs, records["files"])
    verify(bundle, load(bundle / "job.json")["files"])
    require(
        sha(bundle / "job.json") == report["job_sha256"]
        and sha(inputs / "audit.json") == report["inputs_sha256"]
        and report["absent"] == records["absent"],
        "wrong scene or trials",
    )
    require(
        sha(agent / "candidate.py")
        == records["candidate_sha256"]
        == a["candidate_sha256"]
        == report["candidate_sha256"],
        "candidate mismatch",
    )
    require(
        set(records["files"]) == set(a["test"]["baseline"]["cases"]) == set(report["episodes"]),
        "missing trials",
    )
    summary = {}
    digests = {}
    for label in ("baseline", "candidate"):
        cases = {}
        residuals = []
        for name in records["files"]:
            p = physx / (label + "_" + name)
            digests[p.name] = sha(p)
            trace = np.load(p, allow_pickle=False)
            trial = np.load(inputs / name, allow_pickle=False)
            ref = trial["reference"]
            require(
                np.array_equal(ref, trace["reference"])
                and np.array_equal(trace["command"], trial[label]),
                "command mismatch",
            )
            require(
                trace["actual"].shape == ref.shape and np.isfinite(trace["actual"]).all(),
                "incomplete PhysX output",
            )
            d = np.rad2deg(trace["actual"] - ref)
            cases[name] = dict(**stats(d), frames=len(ref))
            residuals.append(d)
        summary[label] = dict(**stats(np.vstack(residuals)), cases=cases)
    ok = better(summary["baseline"], summary["candidate"]) and all(
        summary["candidate"]["cases"][k]["max_deg"] <= v["max_deg"]
        for k, v in summary["baseline"]["cases"].items()
    )
    belief = trust(traces, physx)
    passed = ok and report["passed"]
    verdict = "inconclusive" if not belief["trusted"] else "accepted" if a["accepted"] and passed else "rejected"
    selected = verdict == "accepted"
    require(not out.exists(), "use a new decision path")
    decision = dict(
        identified_model_passed=a["accepted"],
        replay=report["solver"],
        replay_trust=belief,
        physx_passed=passed,
        verdict=verdict,
        selected="candidate.py" if selected else "baseline.py",
        simulation_only=True,
        physical_authorization=False,
        metrics=summary,
        trace_sha256=digests,
        physics_sha256=sha(physx / "result.json"),
        agent_sha256=sha(agent / "result.json"),
    )
    dump(out, decision)
    return decision


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "agent", "inputs", "physx", "out", "traces"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = decide(a.bundle, a.agent, a.inputs, a.physx, a.out, a.traces)
    print(result["verdict"], result["selected"])
