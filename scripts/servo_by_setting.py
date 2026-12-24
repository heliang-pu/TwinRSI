"""Does the servo model hold at another speed setting? Works on the recordings' own time stamps, so logs with a late frame
now and then can be used too.

    python scripts/servo_by_setting.py REAL_ROLLOUTS runs/servo03            errors of the model at settings it never saw
    python scripts/servo_by_setting.py REAL_ROLLOUTS runs/servo03 --fit      its numbers fitted anew for every setting

Needs pyarrow.
"""

import argparse
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twinrsi.common import load  # noqa: E402
from twinrsi.rollouts import JOINTS  # noqa: E402
from twinrsi.servo import KEYS, STEP, _cost, _speed, joint_range, read  # noqa: E402

SETTINGS = [(0.0, 50), (50.0, 50), (0.0, 100)]  # interp_hz, speed_percent
COPIES = (".purged", "processed")


def pick(root):
    """setting -> recordings without a person's hand and without limited joint steps, by session."""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.rglob("episode_success.json")):
        session = str(f.parent.relative_to(root))
        if session.startswith(COPIES) or not (f.parent / "meta/info.json").exists():
            continue
        info = load(f.parent / "meta/info.json")
        for e in load(f)["episodes"]:
            qa, key = e.get("qa"), (e.get("interp_hz"), e.get("speed_percent"))
            by_hand = e.get("human_steps") or e.get("intervention_segments")
            if key in SETTINGS and info["fps"] == 10 and qa and not by_hand and not qa.get("joint_step_warnings"):
                i = e["episode_index"]
                name = info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
                out[key][session].append(f.parent / name)
    return out


def spread(sessions, n):
    """Up to ``n`` recordings, from as many sessions as possible."""
    queues, out = [list(v) for _, v in sorted(sessions.items())], []
    while len(out) < n and any(queues):
        out += [q.pop(0) for q in queues if q]
    return out[:n]


def sent(u, t, interp, period=0.1):
    """When which target went out: the recorder reads the encoder at the end of the period a command was sent in."""
    n = round(interp * period) or 1
    part = np.arange(1, n + 1) / n
    at = (t[1:, None] - period + (part - 1 / n) * period).ravel()
    return at, (u[:-1, None] + (u[1:] - u[:-1])[:, None] * part[None, :, None]).reshape(-1, u.shape[1])


def errors(job):
    """|model - encoder| in degrees, (readings, candidates, joints), and the same for the command."""
    import pyarrow.parquet as pq

    path, interp, trial = job
    columns = ["action", "observation.state", "extra.time_s"]
    table = pq.read_table(path, columns=columns)
    u, actual, t = (np.asarray(table[c].to_pylist(), float) for c in columns)
    u, actual, t = u[:, JOINTS], actual[:, JOINTS], t.reshape(-1)
    at, x = sent(u, t, interp)
    x = np.clip(x, *joint_range(u.shape[1]))
    grid = np.arange(t[0], t[-1] + STEP, STEP)
    newest = np.searchsorted(at, grid + 1e-9, side="right") - 1
    reading = {int(r): k for k, r in enumerate(np.rint((t - t[0]) / STEP))}
    delay, tau, accel, top = trial.T[:, :, None]
    wait = np.rint(trial[:, 0] / STEP).astype(int)
    q, v = np.repeat(actual[:1], len(trial), 0), np.zeros((len(trial), u.shape[1]))
    got = np.empty((len(t), *q.shape))
    for r in range(len(grid)):
        if r in reading:
            got[reading[r]] = q
        k = np.where(r >= wait, newest[np.maximum(r - wait, 0)], -1)[:, None]
        v = _speed(np.where(k >= 0, x[np.maximum(k[:, 0], 0)], actual[0]) - q, v, tau, accel, STEP, top)
        q = q + v * STEP
    return np.abs(np.degrees(got[1:] - actual[1:, None])), np.abs(np.degrees(u[1:] - actual[1:]))


def line(e):
    return f"mean {e.mean():.3f}  P95 {np.percentile(e, 95):.3f}  max {e.max():.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollouts", type=Path)
    p.add_argument("servo", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--logs", type=int, default=50)
    a = p.parse_args()
    model, logs = read(a.servo), pick(a.rollouts)
    own = np.array([[model[k][0] for k in KEYS] + [model.get("speed_rad_s", np.inf)]])
    with mp.get_context("spawn").Pool(12) as pool:
        for key in SETTINGS:
            interp, percent = key
            share = percent / model["settings"]["speed_percent"]
            files = spread(logs[key], 12 if a.fit else a.logs)
            if not a.fit:
                rows = pool.map(errors, [(f, interp, own * [1, 1, 1, share]) for f in files], chunksize=1)
                e, c = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
                better = sum(np.percentile(r[0], 95) < np.percentile(r[1], 95) for r in rows)
                print(f"interp {interp:g} Hz, speed {percent}: {len(files)} logs, {len(c)} readings, deg"
                      f"\n    command  {line(c)}\n    servo    {line(e)}   better in {better}/{len(files)} logs", flush=True)  # fmt: skip
                continue
            axes = ([0, 0.01, 0.02, 0.03], [0.005, 0.015, 0.025, 0.04], np.radians([160, 220, 280, 340, 420, 700, 2000]),
                    np.radians([1e4, 200, 140, 110, 85, 60]))  # fmt: skip  (the first of equal ones is taken)
            for _ in range(2):
                trial = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 4)
                rows = pool.map(errors, [(f, interp, trial) for f in files], chunksize=1)
                cost = sum(_cost(r[0]).sum(1) * len(r[0]) for r in rows)
                d, tau, accel, top = trial[cost.argmin()]
                axes = (np.unique(np.clip(d + 0.005 * np.arange(-2, 3), 0, None)), np.unique(np.clip(tau + 0.005 * np.arange(-2, 3), 0.005, None)),
                        accel + np.radians(20) * np.arange(-3, 4), top * np.array([1.1, 1, 0.9]))  # fmt: skip
            limit = f"top {np.degrees(top):.0f} deg/s" if np.degrees(top) < 1000 else "top speed not reached"
            print(f"interp {interp:g} Hz, speed {percent}: {len(files)} logs -> delay {d * 1e3:.0f} ms, time constant {tau * 1e3:.0f} ms, "
                  f"acceleration {np.degrees(accel):.0f} deg/s2, {limit}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
