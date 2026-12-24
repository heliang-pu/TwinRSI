"""Import real LeRobot v2.1 recordings of the two arms as command and encoder logs.

    twin rollouts examples/sealed-logs.json runs/sealed01          select, copy, hash; the encoder goes to answers/
    twin rollouts inputs runs/sealed01 runs/sealed01_in --servo runs/servo01     replay inputs, from the commands alone
    twin rollouts exam runs/sealed01 --servo runs/servo01 --replay mujoco=DIR    open the answers and grade, once

An episode is used only if it ran with the wanted control settings, nobody touched the arm, and the recorder saw no late
frame and no joint jump. The rule is applied before anything is looked at and every refusal is counted.
"""

from collections import Counter
from pathlib import Path
import numpy as np
from .common import load, dump, sha, require, verify

JOINTS = [i for i in range(14) if i not in (6, 13)]  # 6 and 13 are the grippers
CHANNELS = [f"{s}_j{i}" for s in ("left", "right") for i in range(1, 7)]


def refusal(row, settings):
    """Why this episode is not used, or None."""
    qa = row.get("qa")
    if any(row.get(k) != settings[k] for k in ("interp_hz", "speed_percent")):
        return "control settings differ or were not recorded"
    if qa is None:
        return "no recorder check"
    if row.get("human_steps") or row.get("intervention_segments"):
        return "a person moved the arm"
    if qa.get("review") or qa.get("late_frames") or qa.get("joint_step_warnings"):
        return "recorder reported late frames or joint jumps"
    return None


def collect(spec, dest):
    import pyarrow.parquet as pq

    cfg = load(spec)
    root = (spec.resolve().parent / cfg["rollouts"]).resolve()
    settings = cfg["settings"]
    (dest / "answers").mkdir(parents=True, exist_ok=False)
    rows, refused = [], Counter()
    for entry in cfg["sessions"]:
        folder = root / entry["path"]
        info = load(folder / "meta/info.json")
        require(info["fps"] == settings["hz"], f"{entry['path']}: recorded at {info['fps']} Hz")
        for e in load(folder / "episode_success.json")["episodes"]:
            why = refusal(e, settings)
            if why:
                refused[why] += 1
                continue
            index = e["episode_index"]
            source = folder / info["data_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index
            )
            columns = ["action", "observation.state", "extra.time_s"]
            table = pq.read_table(source, columns=columns)
            command, actual, t = (np.asarray(table[c].to_pylist(), float) for c in columns)
            name = entry["path"].replace("/", "__") + f"__{index:06d}.npz"
            np.savez(dest / name, t=t.reshape(-1), command=command[:, JOINTS])
            np.savez(dest / "answers" / name, actual=actual[:, JOINTS])
            rows.append(
                dict(file=name, sha256=sha(dest / name), answer_sha256=sha(dest / "answers" / name),
                     source_sha256=sha(source),
                     session=entry["path"], success=e["success"], saved_at=e["saved_at"])  # fmt: skip
            )
    require(rows, "no usable episode")
    dump(
        dest / "manifest.json",
        dict(units="rad", settings=settings, channels=CHANNELS, absent=cfg.get("absent", []),
             episodes=rows, refused=dict(refused), spec_sha256=sha(spec)),  # fmt: skip
    )
    print(len(rows), "logs,", sum(refused.values()), "refused", dict(refused))


def questions(root):
    """Settings, absent props and (name, t, command) of a sealed batch. The answers stay shut."""
    cfg = load(root / "manifest.json")
    verify(root, {r["file"]: r["sha256"] for r in cfg["episodes"]})
    rows = []
    for r in cfg["episodes"]:
        with np.load(root / r["file"], allow_pickle=False) as a:
            t, u = a["t"], a["command"]
        require(np.all(np.abs(np.diff(t) * cfg["settings"]["hz"] - 1) < 0.4), "sample gap in " + r["file"])
        rows.append((r["file"], t, u))
    return cfg, rows


def practice(root):
    """Settings and (name, t, command, encoder) of a batch whose exam is over."""
    book = root / "exam.json"
    require(book.exists() and "result" in load(book)[0], f"{root} is still sealed: it cannot be used for fitting")
    cfg, rows = questions(root)
    verify(root / "answers", {r["file"]: r["answer_sha256"] for r in cfg["episodes"]})
    return cfg["settings"], [(n, t, u, np.load(root / "answers" / n)["actual"]) for n, t, u in rows]


def inputs(root, out, servo, every=1):
    """Replay inputs (physics.py) for every ``every``-th log of a sealed batch."""
    from .physics import pack

    cfg, rows = questions(root)
    pack(
        out,
        {name: (u, dict(baseline=u), cfg["settings"]) for name, _, u in rows[::every]},
        servo,
        cfg["absent"],
        batch_sha256=sha(root / "manifest.json"),
    )


def exam(root, servo, fir=None, replays=None, before=None):
    """Grade frozen predictions on a batch nobody has looked at. All predictions are made before the answers are opened.
    ``before``: the servo this one replaces, for comparison."""
    from . import dynamics
    from .exam import sit
    from .servo import predict, read

    cfg, rows = questions(root)
    spec, model = cfg["settings"], read(servo)
    said = {"command": {n: u for n, _, u in rows}, "servo": {n: predict(model, u, spec) for n, _, u in rows}}
    pins = {"batch": sha(root / "manifest.json"), "servo": sha(servo / "servo.json")}
    if before:
        old = read(before)
        said["servo_before"] = {n: predict(old, u, spec) for n, _, u in rows}
        pins["servo_before"] = sha(before / "servo.json")
    if fir:
        old = load(fir / "candidate.json")
        said["fir"] = {n: dynamics.predict(old, u, t, spec) for n, t, u in rows}
        pins["fir"] = sha(fir / "candidate.json")
    for name, folder in (replays or {}).items():
        report = load(folder / "result.json")
        require(report["servo_sha256"] == pins["servo"], f"{name}: replay of another servo")
        said[name] = {}
        for n in report["episodes"]:
            with np.load(folder / ("baseline_" + n), allow_pickle=False) as a:
                require(np.array_equal(a["command"], said["command"][n]), f"{name}: another command")
                said[name][n] = a["actual"]
            pins[f"{name}/{n}"] = sha(folder / ("baseline_" + n))

    def grade():
        verify(root / "answers", {r["file"]: r["answer_sha256"] for r in cfg["episodes"]})
        truth = {n: np.load(root / "answers" / n)["actual"] for n, *_ in rows}

        def one(pred, names):
            return {n: dynamics.stats(np.degrees(pred[n] - truth[n])) for n in names}

        out = {}
        for name, pred in said.items():
            logs, plain = one(pred, pred), one(said["command"], pred)
            out[name] = dict(
                **dynamics.stats(np.vstack([np.degrees(pred[n] - truth[n]) for n in pred])),
                logs=len(pred),
                better_than_command=sum(logs[n]["p95_deg"] < plain[n]["p95_deg"] for n in pred),
                command_p95_deg_on_these=dynamics.stats(
                    np.vstack([np.degrees(said["command"][n] - truth[n]) for n in pred])
                )["p95_deg"],
                episodes=logs,
            )
        return dict(logs=len(rows), samples=sum(q.size for q in truth.values()), predictors=out)

    result = sit(root / "exam.json", pins, grade)
    for name, r in result["predictors"].items():
        print(f"{name:12s} mean {r['mean_deg']:.3f}  P95 {r['p95_deg']:.3f}  max {r['max_deg']:.2f} deg"
              f"  better than the command in {r['better_than_command']}/{r['logs']} logs")  # fmt: skip
    return result


if __name__ == "__main__":
    import argparse
    import sys

    mode = sys.argv[1] if sys.argv[1:2] in (["exam"], ["inputs"]) else "collect"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if mode == "collect":
        p.add_argument("spec", type=Path)
        p.add_argument("dest", type=Path)
        a = p.parse_args()
        collect(a.spec, a.dest)
    else:
        p.add_argument("mode")
        p.add_argument("root", type=Path)
        p.add_argument("--servo", type=Path, required=True)
        if mode == "inputs":
            p.add_argument("out", type=Path)
            p.add_argument("--every", type=int, default=1, help="only every N-th log")
            a = p.parse_args()
            inputs(a.root, a.out, a.servo, a.every)
        else:
            p.add_argument("--fir", type=Path)
            p.add_argument("--before", type=Path, help="the servo this one replaces")
            p.add_argument("--replay", action="append", default=[], metavar="NAME=DIR")
            a = p.parse_args()
            exam(a.root, a.servo, a.fir, {k: Path(v) for k, v in (x.split("=", 1) for x in a.replay)}, a.before)
