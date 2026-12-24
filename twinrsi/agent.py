"""Bounded program search for offline trajectory tracking. No robot or device interface."""

from pathlib import Path
import difflib
import numpy as np
from . import providers
from .common import load, sha, dump, require
from .dynamics import dataset, predict, stats

# Only this closed set of expressions can enter generated Python.
# Inputs are the current and past reference increments, never encoder labels.
LIBRARY = {
    "lead": "d",
    "brake": "prev",
    "turn": "np.where(d * prev < 0, d, 0.0)",
    "start": "np.where(np.abs(prev) < 0.1, d, 0.0)",
    "saturation": "np.tanh(d / 0.25)",
    "fast": "np.where(np.abs(d) > 2.0, d, 0.0)",
    "curvature": "np.clip(d - prev, -0.6, 0.6)",
}


def source(program):
    lines = [
        '"""Generated offline tracking experiment. Input and output in radians."""',
        "import numpy as np",
        "",
        "SIMULATION_ONLY = True",
        "",
        "def policy(reference):",
        "    d = np.rad2deg(np.diff(reference, axis=0, prepend=reference[:1]))",
        "    prev = np.concatenate([np.zeros_like(d[:1]), d[:-1]])",
        "    correction = np.zeros_like(d)",
    ]
    for name, gain in program:
        from .coder import expression

        term = (
            expression(name[5:])
            if isinstance(name, str) and name.startswith("expr:")
            else LIBRARY.get(name)
        )
        require(term and type(gain) in (float, int) and abs(gain) <= 1, "invalid edit")
        lines.append(f"    correction += {float(gain)!r} * ({term})")
    lines.append("    return reference + np.deg2rad(np.clip(correction, -1.0, 1.0))")
    return "\n".join(lines) + "\n"


def compile_policy(program):
    # Generate from fixed tokens and finite numeric literals. Never evaluate a supplied file.
    scope = {"__builtins__": {}, "np": np}
    code = source(program).replace("import numpy as np", "")
    exec(compile(code, "<TwinRSI offline candidate>", "exec"), scope)
    return scope["policy"]


def score(program, group, model, cfg):
    policy = compile_policy(program)
    errors = []
    cases = {}
    for name, t, ref, _ in group:
        u = policy(ref)
        require(
            u.shape == ref.shape and np.max(abs(u - ref)) <= np.deg2rad(1) + 1e-9,
            "policy exceeds edit bound",
        )
        pred = predict(model, u, t, cfg["settings"])
        residual = np.rad2deg(pred - ref)
        peak = np.unravel_index(np.argmax(abs(residual)), residual.shape)
        cases[name] = dict(
            **stats(residual),
            worst_step=int(peak[0]),
            channel=cfg["channels"][peak[1]],
            frames=len(t),
        )
        errors.append(residual)
    return dict(**stats(np.vstack(errors)), cases=cases)


def better(a, b):
    return (
        b["p95_deg"] < a["p95_deg"]
        and b["mean_deg"] < a["mean_deg"]
        and b["max_deg"] <= a["max_deg"] + 1e-7
        and all(b["cases"][k]["p95_deg"] <= v["p95_deg"] + 1e-7 for k, v in a["cases"].items())
    )


def evolve(root, response, out, rounds=4, ollama=None, *, provider="ollama", model_id=None):
    if ollama is not None:
        require(provider == "ollama" and model_id is None, "conflicting model settings")
        model_id = ollama
    generator = providers.check(provider, model_id)
    cfg, groups = dataset(root)
    report = load(response / "result.json")
    require(
        report["accepted"]
        and report["manifest_sha256"] == sha(root / "manifest.json")
        and report["model_sha256"] == sha(response / "candidate.json"),
        "unvalidated plant or changed traces",
    )
    model = load(response / "candidate.json")
    require(
        model["channels"] == cfg["channels"] and 1 <= rounds <= 8,
        "check channels and search budget",
    )
    out.mkdir(parents=True, exist_ok=False)
    trace = []
    current = []

    def evaluate(program):
        return score(program, groups["fit"], model, cfg)

    best = evaluate(current)
    feedback = []
    seen = set()
    log = []
    (out / "baseline.py").write_text(source(current))
    for i in range(rounds):
        # Compare single-expression edits on exactly the same reference episodes.
        proposals = []
        if model_id:
            from .coder import propose

            replies = propose(model_id, i, best, feedback, out, provider=provider)
            for expr in replies:
                if not isinstance(expr, str) or expr in seen:
                    continue
                seen.add(expr)
                program = [("expr:" + expr, 1.0)]
                try:
                    policy = compile_policy(program)
                    rest = np.zeros((3, len(cfg["channels"])))
                    require(np.array_equal(policy(rest), rest), "nonzero at rest")
                    metrics = evaluate(program)
                except (ValueError, TypeError, SyntaxError, OverflowError) as err:
                    feedback.append(dict(expr=expr[:256], rejected=str(err)[:70]))
                    continue
                feedback.append(
                    dict(
                        expr=expr,
                        mean=metrics["mean_deg"],
                        p95=metrics["p95_deg"],
                        worst=metrics["max_deg"],
                    )
                )
                proposals.append(dict(program=program, fit=metrics))
        else:
            for term in LIBRARY:
                for gain in [-0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 0.75]:
                    program = current + [(term, gain / (2 ** (i // 2)))]
                    metrics = evaluate(program)
                    proposals.append(dict(program=program, fit=metrics))
        valid = [p for p in proposals if better(best, p["fit"])]
        dump(out / f"round_{i}.json", proposals)
        log.append(dict(round=i, asked=len(replies) if model_id else len(proposals),
                        new_and_valid=len(proposals), better=len(valid)))  # fmt: skip
        if not proposals:
            print(f"round {i}: {generator} gave nothing new that is valid ({log[-1]['asked']} replies)")
        if not valid:
            if model_id:
                continue
            break
        winner = min(valid, key=lambda x: x["fit"]["p95_deg"])
        best = winner["fit"]
        current = winner["program"]
        (out / f"round_{i}.py").write_text(source(current))
        trace.append(winner)
    candidate = out / "candidate.py"
    candidate.write_text(source(current))
    (out / "change.diff").write_text(
        "".join(
            difflib.unified_diff(
                source([]).splitlines(True),
                source(current).splitlines(True),
                fromfile="baseline.py",
                tofile="candidate.py",
            )
        )
    )
    summary = dict(
        simulation_only=True,
        physical_authorization=False,
        generator=generator,
        provider=provider if model_id else "bounded_search",
        model_feedback=feedback,
        rounds=log,
        engine="identified causal FIR; no contact dynamics",
        plant_sha256=report["model_sha256"],
        manifest_sha256=report["manifest_sha256"],
        candidate_sha256=sha(candidate),
        edits=current,
        history=trace,
    )
    dump(out / "proposal.json", summary)
    for split in ("validation", "test"):
        base, new = [score(p, groups[split], model, cfg) for p in ([], current)]
        summary[split] = dict(baseline=base, candidate=new, improved=better(base, new))
        print(split, base["p95_deg"], new["p95_deg"], better(base, new))
    summary["accepted"] = all(summary[k]["improved"] for k in ("validation", "test"))
    summary["selected"] = "candidate.py" if summary["accepted"] else "baseline.py"
    dump(out / "result.json", summary)
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "response", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rounds", type=int, default=4)
    providers.add_options(p)
    a = p.parse_args()
    backend, name = providers.override(a) or ("ollama", None)
    try:
        evolve(a.root, a.response, a.out, a.rounds, provider=backend, model_id=name)
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))
