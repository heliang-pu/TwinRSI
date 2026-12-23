"""Recompute the independent Isaac check before selecting a policy in the offline workspace."""

from pathlib import Path
import numpy as np
from .common import load, dump, sha, verify, require
from .dynamics import stats
from .agent import better


def decide(bundle, agent, inputs, physx, out):
    a = load(agent / "result.json")
    report = load(physx / "result.json")
    records = load(inputs / "audit.json")
    verify(inputs, records["files"])
    verify(bundle, load(bundle / "job.json")["files"])
    require(
        sha(bundle / "job.json") == report["job_sha256"]
        and sha(inputs / "audit.json") == report["inputs_sha256"],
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
            ref = trial["baseline"]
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
    selected = a["accepted"] and ok and report["passed"]
    require(not out.exists(), "use a new decision path")
    decision = dict(
        identified_model_passed=a["accepted"],
        physx_passed=ok and report["passed"],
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
    for k in ("bundle", "agent", "inputs", "physx", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(decide(a.bundle, a.agent, a.inputs, a.physx, a.out)["selected"])
