"""Writes down what a program tells its arm and what the arm answers, for the twin to repeat.

    from twinrsi.recorder import recording
    with recording(arm, folder / "arm.npz") as arm:          # around the calls that use ``arm``
        execute(arm, ...)

    twin recorder runs/some_run/arm.npz --measured runs/measured01      is this still the arm that was calibrated?

The wrapped arm behaves like the arm itself. The recorder sends nothing, asks the arm for nothing the program did not ask,
and does its bookkeeping after the call went through (a few microseconds). The file is written when the block ends, however
it ends. What is kept, each with its time: joint targets, joint readings with the gripper's opening, gripper targets and the
speed setting (the attributes ``_grip_width_m`` and ``_speed_percent`` the live program sets on its arm).

A recording listed under "recordings" in calibration.json takes part in the next calibration (measured.py).
"""

import argparse
import contextlib
import json
import time
from pathlib import Path
import numpy as np
from .common import require
from .servo import KEYS, STEP, _speed, around, halves

SET = {"_grip_width_m": "grip", "_speed_percent": "speed"}
ALARM = 0.3  # rad, TRACK_TOL_RAD: the live program stops when a reading is this far behind the newest target


class Recorder:
    """Stands between a program and its arm object."""

    def __init__(self, arm, clock=time.monotonic):
        rows = {k: [] for k in ("command", "read", "width", "after", "grip", "speed")}
        for name, value in dict(_arm_=arm, _clock_=clock, _rows_=rows).items():
            object.__setattr__(self, name, value)

    def __getattr__(self, name):  # everything not defined here is the arm's own
        return getattr(self._arm_, name)

    def __setattr__(self, name, value):
        setattr(self._arm_, name, value)
        if name in SET:
            self._rows_[SET[name]].append((self._clock_(), float(value)))

    def command(self, q):
        out = self._arm_.command(q)
        self._rows_["command"].append((self._clock_(), *map(float, q)))
        return out

    def read(self):
        q = self._arm_.read()
        now = self._clock_()
        self._rows_["read"].append((now, *map(float, q)))
        self._rows_["width"].append((now, float(getattr(self._arm_, "gripper_width_m", float("nan")))))
        self._rows_["after"].append((now, float(len(self._rows_["command"]))))  # targets sent before this reading
        return q


def save(recorder, path):
    joints = max((len(r) - 1 for r in recorder._rows_["command"] + recorder._rows_["read"]), default=6)
    out = {}
    for name, rows in recorder._rows_.items():
        table = np.array(rows, float).reshape(len(rows), 1 + (joints if name in ("command", "read") else 1))
        out[name + "_t"], out[name] = table[:, 0], table[:, 1:].squeeze(-1) if name not in ("command", "read") else table[:, 1:]
    with open(path, "wb") as f:
        np.savez(f, **out)


@contextlib.contextmanager
def recording(arm, path, clock=time.monotonic):
    r = Recorder(arm, clock)
    try:
        yield r
    finally:
        try:
            save(r, path)
        except Exception as why:  # a full disk must not hide what the program itself wants to report
            print(f"recorder: nothing written to {path}: {why}")


def read_log(path):
    with np.load(path, allow_pickle=False) as a:
        log = dict(a)
    require(len(log["command"]) and len(log["read"]), f"{path}: nothing was sent or nothing was read")
    return log


def replay(log, servo, percent=60, trial=None):
    """Joint readings the servo model expects at the times of the recorded ones, (readings, J). ``percent``: speed setting
    until the recording says otherwise. ``trial``: rows of delay, time constant and acceleration to use instead of the
    model's; the result then is (readings, rows, J)."""
    t, x, joints = log["command_t"], log["command"], log["command"].shape[1]
    if trial is None:
        delay, tau, accel = (np.asarray(servo[k][:joints], float)[None] for k in KEYS)
    else:
        delay, tau, accel = (np.repeat(column[:, None], joints, 1) for column in np.asarray(trial, float)[:, :3].T)
    lower, upper = np.asarray(servo["range_rad"])[:, :joints]
    top = servo.get("speed_rad_s", np.inf) / servo["settings"]["speed_percent"]
    first = int(np.searchsorted(log["read_t"], t[0], side="right")) - 1
    start = np.array(log["read"][max(first, 0)], float)
    q, v, wait = np.repeat(start[None], len(delay), 0), np.zeros(delay.shape), np.rint(delay / STEP).astype(int)
    grid = np.arange(t[0], max(log["read_t"][-1], t[-1]) + 2 * STEP, STEP)
    newest = np.searchsorted(t, grid + 1e-9, side="right") - 1
    setting = np.r_[percent, log["speed"]][np.searchsorted(log["speed_t"], grid, side="right")]
    path, each = np.empty((len(grid), *delay.shape)), np.arange(joints)
    for k in range(len(grid)):
        path[k] = q
        goal = np.where(k >= wait, np.clip(x[newest[np.maximum(k - wait, 0)], each], lower, upper), start)
        v = _speed(goal - q, v, tau, accel, STEP, top * setting[k])
        q = q + v * STEP
    at = np.clip((log["read_t"] - grid[0]) / STEP, 0, len(grid) - 1)
    i = np.minimum(at.astype(int), len(grid) - 2)
    out = path[i] + (at - i)[:, None, None] * (path[i + 1] - path[i])
    return out[:, 0] if trial is None else out


def estimates(log, servo):
    """What this run says on its own about delay, time constant and acceleration, from either half: (2, 3)."""
    use, trial = log["after"] > 0, around(servo)
    return halves(np.degrees(np.abs(replay(log, servo, trial=trial) - log["read"][:, None]))[use], trial)


def check(log, servo, measured=None):
    """The model against a run, and how close the program came to its own alarm. ``measured``: measured.json, to tell whether
    the arm still answers as it did when it was calibrated."""
    use = log["after"] > 0
    told, seen = log["command"][log["after"][use].astype(int) - 1], log["read"][use]
    model = replay(log, servo)[use]
    lag, expected = np.abs(told - seen).max(1), np.abs(told - model).max(1)

    def size(e):
        e = np.degrees(np.abs(e))
        return dict(mean_deg=float(e.mean()), p95_deg=float(np.percentile(e, 95)), max_deg=float(e.max()))

    out = dict(
        seconds=float(log["read_t"][-1] - log["command_t"][0]),
        targets=len(log["command"]),
        readings=int(use.sum()),
        speed_settings=sorted(set(log["speed"].tolist())),
        command=size(told - seen),
        servo=size(model - seen),
        largest_lag_rad=dict(measured=float(lag.max()), model=float(expected.max()), alarm=ALARM),
    )
    if measured:
        from .measured import response

        spread = measured["servo"]
        off = response(estimates(log, servo).mean(0)) - response([servo[k][0] for k in KEYS])
        far = float(off @ np.linalg.solve(np.add(spread["cov"], spread["one_log_cov"]), off))
        out["as_calibrated"] = dict(off=dict(zip(spread["names"], off.tolist())), far=far, limit=spread["limit"],
                                    ok=far < spread["limit"])  # fmt: skip
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path)
    p.add_argument("--measured", type=Path, required=True, help="a folder made by twin calibrate")
    a = p.parse_args()
    from .measured import read

    known = read(a.measured)
    result = check(read_log(a.log), known["servo"]["model"], known)
    print(json.dumps(result, indent=1))
    print("the arm answers as calibrated" if result["as_calibrated"]["ok"] else "calibrate again before trusting the twin")
