"""The arm's joint response as a physical servo, identified from command and encoder logs.

The arm is sent a target every 1/interp_hz seconds and holds it until the next one. Inside the arm each joint chases the
newest target: its speed is proportional to what is left, never more than it can still brake away within the acceleration
limit, and changes no faster than that limit. Three numbers per joint: delay from sending a target to the joint going after
it, time constant, acceleration. Two more belong to the arm as a whole: the top speed its speed setting allows, and the
range each joint stops at. Logs recorded at speed settings 50 and 100 ask for the same acceleration
(scripts/servo_by_setting.py), so the setting is taken to limit the speed only.

dynamics.py predicts the encoder at the log's own sample times and only for the logged command profile. This model gives
position and velocity at any time and for any command stream, so a simulated arm can be made to follow it.
"""

from pathlib import Path
import numpy as np
from .common import load, dump, sha, require
from .dynamics import dataset, stats

STEP = 0.005  # s, integration step of the response
KEYS = ("delay_s", "tau_s", "accel_rad_s2")  # one number per joint each
# What is tried: every combination of the coarse values, then every combination of steps around the best one. The numbers
# trade off against each other, so searching them one by one gets stuck. The last column is the top speed at setting 100.
COARSE = (
    np.arange(0, 0.031, 0.01),
    np.array([0.005, 0.015, 0.025, 0.04, 0.06]),
    np.radians([160, 220, 280, 340, 400, 700, 2000]),
    np.radians([140, 160, 180, 200, 220, np.inf]),
)
FINE = (0.005 * np.arange(-2, 3), 0.005 * np.arange(-2, 3), np.radians(20) * np.arange(-3, 4), np.radians(5) * np.arange(-2, 3))
# What is tried around a finished model to see how much one recording differs from another.
NEAR = (0.005 * np.arange(-2, 3), 0.005 * np.arange(-3, 4), np.radians(20) * np.arange(-4, 5))
# Where the joints stop. The vendor's numbers; the logs show J4 and J5 stopping there whatever they are told. J6 is an
# exception: the vendor says 120 degrees, these arms followed commands to 150 (the furthest seen, not a stop).
RANGE = np.radians([[-150, 0, -170, -100, -70, -150], [150, 180, 0, 100, 70, 150]])


def stream(command, settings, step=STEP):
    """The newest target the arm has been sent, every ``step`` seconds between the first and the last encoder reading.

    The recorder's loop cuts the way to the next command into interp_hz / hz parts, sends the end of the first part at once
    and the others evenly over the period, waits for the period to end, then reads the encoder. So the command itself goes
    out one part before the reading it is logged with. Row k * round(1 / (hz * step)) is the moment of reading k."""
    hz, rate = settings["hz"], settings["interp_hz"] or settings["hz"]
    sub, hold = round(1 / (hz * step)), round(1 / (rate * step))
    require(
        abs(sub * hz * step - 1) < 1e-9 and abs(hold * rate * step - 1) < 1e-9 and sub % hold == 0,
        "command rates do not fit the integration step",
    )
    at = np.minimum((np.arange((len(command) - 1) * sub + 1) // hold + 1) * hold / sub, len(command) - 1)
    i = np.minimum(at.astype(int), len(command) - 2)
    w = (at - i)[:, None]
    return command[i] * (1 - w) + command[i + 1] * w


def follow(model, target, step=STEP, start=None):
    """Joint position and velocity (rad, rad/s) every ``step`` seconds; row k is the moment target k (T, J) goes out.
    ``start``: where the arm stands at first, by default at the first target."""
    delay, tau, accel = (np.asarray(model[k], float) for k in KEYS)
    top = model.get("speed_rad_s", np.inf)
    if "range_rad" in model:
        target = np.clip(target, *np.asarray(model["range_rad"]))
    joints = np.arange(target.shape[1])
    wait = np.rint(delay / step).astype(int)
    first = q = np.array(target[0] if start is None else start, float)
    v = np.zeros_like(q)
    out = np.empty((2, *target.shape))
    for k in range(len(target)):
        out[0, k], out[1, k] = q, v
        goal = np.where(k >= wait, target[np.maximum(k - wait, 0), joints], first)
        v = _speed(goal - q, v, tau, accel, step, top)
        q = q + v * step
    return out[0], out[1]


def _speed(left, v, tau, accel, step, top=np.inf):
    far = np.abs(left)
    want = np.sign(left) * np.minimum(np.minimum(far / tau, np.sqrt(2 * accel * far)), np.minimum(far / step, top))
    return v + np.clip(want - v, -accel * step, accel * step)


def respond(model, command, settings, step=STEP):
    """Joint position and velocity every ``step`` seconds from the first encoder reading to the last."""
    return follow(model, stream(command, settings, step), step, start=command[0])


def predict(model, command, settings, step=STEP):
    """The encoder readings logged with the commands."""
    return respond(model, command, settings, step)[0][:: round(1 / (settings["hz"] * step))]


def resample(q, v, step, dt, samples):
    """Position and velocity at 0, dt, 2 dt ... for a simulator whose own step is not ``step``."""
    at, grid = np.arange(samples) * dt, np.arange(len(q)) * step
    return tuple(np.stack([np.interp(at, grid, x) for x in y.T], 1) for y in (q, v))


def _errors(group, settings, trial):
    """|simulated - encoder| (deg) of C candidates: rows of delay, time constant, acceleration and top speed."""
    delay, tau, accel, top = trial.T[:, :, None]
    wait, rows = np.rint(delay / STEP).astype(int), []
    for _, _, u, actual in group:
        joints = np.arange(u.shape[1])
        x = np.clip(stream(u, settings), *joint_range(len(joints)))
        sub = (len(x) - 1) // (len(u) - 1)
        got = np.empty((len(u), len(trial), len(joints)))
        q, v = np.repeat(u[:1], len(trial), 0), np.zeros(got.shape[1:])
        for k in range(len(x)):
            if k % sub == 0:
                got[k // sub] = q
            goal = np.where(k >= wait, x[np.maximum(k - wait, 0), joints], u[0])
            v = _speed(goal - q, v, tau, accel, STEP, top)
            q = q + v * STEP
        rows.append(np.abs(np.degrees(got - actual[:, None])))
    return np.concatenate(rows)


def _cost(errors):
    return (np.minimum(errors, 1.5) + 0.15 * errors).mean(0)  # a caught arm must not decide the fit


def joint_range(joints):
    return np.tile(RANGE, joints // 6)


def _trials(axes, share):
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    grid = np.unique(np.maximum(grid, [0, STEP, np.radians(20), np.radians(20)]).round(9), axis=0)
    grid = grid[np.argsort(-grid[:, 3], kind="stable")]  # a top speed no log reached makes no difference: "none" wins the tie
    return grid * [1, 1, 1, share]


def fit(group, cfg):
    """The best candidate: one set of numbers for all joints, and one per joint."""
    n, share = len(cfg["channels"]), cfg["settings"]["speed_percent"] / 100
    trial = _trials(COARSE, share)
    best = trial[_cost(_errors(group, cfg["settings"], trial)).sum(1).argmin()] / [1, 1, 1, share]
    trial = _trials([b + step for b, step in zip(best, FINE)], share)
    cost = _cost(_errors(group, cfg["settings"], trial))
    one = cost.sum(1).argmin()
    top = trial[one, 3]
    trial, cost = trial[trial[:, 3] == top], cost[trial[:, 3] == top]
    return {
        shared: dict(
            {k: trial[pick, i].tolist() for i, k in enumerate(KEYS)},
            **({"speed_rad_s": float(top)} if np.isfinite(top) else {}),
            range_rad=joint_range(n).tolist(),
            channels=cfg["channels"],
            settings=cfg["settings"],
            shared=shared,
            simulation_only=True,
            physical_authorization=False,
        )
        for shared, pick in ((True, np.full(n, cost.sum(1).argmin())), (False, cost.argmin(0)))
    }


def around(model):
    """Candidates around a model: rows of delay, time constant, acceleration, and the model's top speed."""
    axes = [model[k][0] + step for k, step in zip(KEYS, NEAR)] + [np.array([model.get("speed_rad_s", np.inf)])]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    return np.unique(np.maximum(grid, [0, STEP, np.radians(20), 0]).round(9), axis=0)


def halves(errors, trial):
    """The best candidate for the first and for the second half of a recording, (2, 3). ``errors``: (samples, C, J) deg."""
    return np.array([trial[_cost(e).sum(1).argmin(), :3] for e in np.array_split(errors, 2)])


def lively(command, hz):
    """Does the arm move enough in both halves of a recording to tell how it moves?"""
    fast = np.abs(np.diff(command, axis=0)).max(1) * hz > np.radians(10)
    return all(half.mean() > 0.1 for half in np.array_split(fast, 2))


def estimates(group, settings, model):
    """What each log says on its own about delay, time constant and acceleration, from either half: (logs, 2, 3)."""
    trial = around(model)
    logs = [log for log in group if lively(log[2], settings["hz"])]
    return np.array([halves(_errors([log], settings, trial), trial) for log in logs]).reshape(-1, 2, 3)


def score(model, group, settings):
    """Encoder error of a model (None: the arm is where it was told to be), overall, per joint and per log."""
    errors = {
        name: np.degrees((predict(model, u, settings) if model else u) - q) for name, _, u, q in group
    }
    return dict(**stats(np.vstack(list(errors.values()))), episodes={k: stats(e) for k, e in errors.items()})


def improved(base, new):
    return new["p95_deg"] < base["p95_deg"] and new["mean_deg"] < base["mean_deg"]


def identify(root, out, opened=()):
    """Fit on the fit logs, choose on the validation logs. One set of numbers for all joints is preferred: it is kept unless
    fitting every joint on its own is more than 10 % better on logs the fit has not seen. ``opened``: sealed batches whose
    exam is over; every other log of theirs goes to the fit, the rest to validation."""
    cfg, splits = dataset(root)
    for batch in opened:
        from .rollouts import practice

        settings, rows = practice(batch)
        require(settings == cfg["settings"], f"{batch}: other control settings")
        splits["fit"] = splits["fit"] + rows[::2]
        splits["validation"] = splits["validation"] + rows[1::2]
    out.mkdir(parents=True, exist_ok=False)
    choice = {
        shared: (model, score(model, splits["validation"], cfg["settings"]))
        for shared, model in fit(splits["fit"], cfg).items()
    }
    better = choice[False][1]["p95_deg"] < 0.9 * choice[True][1]["p95_deg"]
    model = choice[not better][0]
    dump(out / "servo.json", model)
    summary = dict(
        manifest_sha256=sha(root / "manifest.json"),
        opened_sha256=[sha(batch / "manifest.json") for batch in opened],
        model_sha256=sha(out / "servo.json"),
        settings=cfg["settings"],
        shared=model["shared"],
        validation_p95_deg={"shared": choice[True][1]["p95_deg"], "per_joint": choice[False][1]["p95_deg"]},
        fastest_command_deg_s=float(
            max(np.degrees(np.abs(np.diff(u, axis=0))).max() for g in splits.values() for _, _, u, _ in g)
            * cfg["settings"]["hz"]
        ),
        simulation_only=True,
        physical_authorization=False,
    )
    for key in ("validation", "test"):
        base, new = (score(m, splits[key], cfg["settings"]) for m in (None, model))
        summary[key] = dict(baseline=base, candidate=new, improved=improved(base, new))
        print(key, "command", round(base["p95_deg"], 3), "servo", round(new["p95_deg"], 3), "deg P95")
    summary["accepted"] = all(summary[k]["improved"] for k in ("validation", "test"))
    dump(out / "result.json", summary)
    return summary


def read(folder):
    """The model of an accepted identification."""
    report = load(folder / "result.json")
    require(
        report["accepted"] and report["model_sha256"] == sha(folder / "servo.json"),
        "servo not accepted or changed",
    )
    return load(folder / "servo.json")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--opened", type=Path, action="append", default=[], help="a sealed batch whose exam is over")
    a = p.parse_args()
    identify(a.root, a.out, a.opened)
