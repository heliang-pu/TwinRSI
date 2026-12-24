"""Many goes of a cup program on the twin, each with its own cup, its own station errors and its own trouble.

    twin trials examples/cup-live.json runs/trials_live --servo runs/servo03 --measured runs/measured01 --worlds station

The same seed is the same world for every program, so two programs are compared go by go. There are two kinds of worlds:

  station   the station as it was measured (measured.py): every go draws the arm's response, the disagreement between cameras
            and arm, and the cup from the measured spreads, nothing else goes wrong
  stress    the same, and up to two of nine troubles on top (after Table 2 of the Narcissus paper). How large they are is a
            guess. They show what a program does when something breaks, not how often it will succeed on the real station
"""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from dataclasses import asdict
from math import comb
from pathlib import Path
import numpy as np
from .common import dump, load, require, sha

SETS = {  # improve.py draws its exam worlds elsewhere
    "dev": dict(seeds=range(0, 240)),
    "station": dict(seeds=range(5_000, 5_240), stress=False),
    "validation": dict(seeds=range(10_000, 10_480)),
}
WITHIN = 0.015  # m from the spout; the live program refuses to pour when the cup is further off
GENTLE = 3.0  # N, contact with machine, table or tray that still counts as clean


def _delay(r):
    return dict(delay_s=r.uniform(0.02, 0.08))


def _drift(r):
    a, size = r.uniform(0, 2 * np.pi), r.uniform(0.003, 0.010)
    return dict(machine_xy=(size * np.cos(a), size * np.sin(a)))


def _camera(r):
    return dict(camera_noise=r.uniform(0.002, 0.005), camera_miss=r.uniform(0.2, 0.5))


def _droop(r):
    return dict(droop=r.uniform(0.003, 0.010))


def _cutoff(r):
    return dict(cutoff=(r.uniform(3, 11), r.uniform(0.2, 0.8), r.uniform(0, 0.3)))


def _jaw(r):
    return dict(jaw_bias=r.uniform(-0.004, 0.004), jaw_force=r.uniform(0.3, 0.8))


def _skew(r):
    return dict(jaw_lead=r.uniform(0.003, 0.010) * r.choice([-1, 1]))


def _stall(r):
    return dict(stalls=[(r.uniform(1, 11), r.uniform(0.2, 0.8))])


def _cling(r):
    return dict(stick_s=r.uniform(0.1, 0.5))


TROUBLES = {
    "transport delay": _delay, "machine moved": _drift, "camera noise and dropouts": _camera, "gravity droop": _droop,
    "gripper motor gives way": _cutoff, "gripper bias, weak grip": _jaw, "one jaw ahead": _skew, "bus stall": _stall,
    "cup clings to a pad": _cling,
}  # fmt: skip


def world(seed, measured, stress=True, new_places=False):
    """The bench of one go and the names of its troubles. ``measured``: the content of measured.json."""
    from .bench import World
    from .measured import draw

    r = np.random.default_rng(seed)
    if new_places:  # outside the part of the tray the cup stood on so far
        xy = (r.uniform(0.30, 0.38), r.choice([r.uniform(-0.06, -0.02), r.uniform(0.04, 0.08)]))
    else:
        xy = (r.uniform(0.295, 0.360), r.uniform(-0.02, 0.04))
    w = dict(cup_xy=tuple(map(float, xy)), **draw(measured, r))
    names = list(r.choice(list(TROUBLES), size=r.choice([0, 1, 2], p=[0.2, 0.5, 0.3]), replace=False)) if stress else []
    for name in names:
        for k, v in TROUBLES[name](r).items():
            w[k] = w[k] + v if k == "delay_s" else v
    return World(**w), names


def judge(bench, stopped):
    """None for a good go, else why not. Uses the truth; the program never sees any of this."""
    at, tilt = bench.truth()
    off = float(np.linalg.norm(at[:2] - bench.spout()))
    bumps = {" / ".join(k): round(v, 1) for k, v in bench.bumps.items()}
    hit = next((k for k, v in bumps.items() if v > GENTLE and k != "bench / cup"), None)
    if stopped[0]:
        why = f"stopped at {stopped[0]}: {stopped[1]}"
    elif tilt > 5:
        why = "the cup lies on its side"
    elif abs(at[2] - bench.world.plate_z) > 0.004:
        why = "the cup is not on the drip plate"
    elif off > WITHIN:
        why = f"the cup stands {off * 1000:.0f} mm beside the spout"
    elif hit:
        why = f"contact {hit}"
    else:
        why = None
    return dict(why=why, off_mm=round(off * 1000, 2), tilt_deg=round(tilt, 1), bumps=bumps, seconds=round(bench.t, 1))


_bench = None


def _start(scene, servo):
    global _bench
    from .bench import Bench
    from .skill import Kinematics

    b = Bench(scene, servo)
    _bench = b, Kinematics(b)


def _go(job):
    from .bench import Diverged
    from .skill import PARK, Run

    seed, program, measured, stress, new_places = job
    b, kin = _bench
    w, names = world(seed, measured, stress, new_places)
    run = Run(b.reset(w, PARK, seed), kin, program)
    try:
        score = judge(b, run.go())
    except Diverged as broken:
        score = dict(why=f"void: {broken}", off_mm=0.0, tilt_deg=0.0, bumps={}, seconds=round(b.t, 1))
    return dict(seed=seed, **score, troubles=names, world=asdict(w), log=run.log)


def goes(program, measured, scene, servo, seeds, stress=True, new_places=False, workers=None):
    """One row per seed."""
    return each([program], measured, scene, servo, seeds, stress, new_places, workers)[0]


def each(programs, measured, scene, servo, seeds, stress=True, new_places=False, workers=None):
    """The rows of several programs on the same worlds."""
    workers = workers or max(1, min(12, (os.cpu_count() or 2) // 2))
    jobs = [(s, p, measured, stress, new_places) for p in programs for s in seeds]
    with mp.get_context("spawn").Pool(workers, _start, (str(scene), servo)) as pool:
        rows = pool.map(_go, jobs, chunksize=max(1, min(10, len(jobs) // (4 * workers))))
    return [rows[i : i + len(seeds)] for i in range(0, len(rows), len(seeds))]


def at_least(good, goes, sure=0.95):
    """The success rate that so many good goes prove with this confidence (one-sided Clopper-Pearson bound)."""
    low, high = 0.0, good / goes
    for _ in range(40):
        p = (low + high) / 2
        luck = sum(comb(goes, k) * p**k * (1 - p) ** (goes - k) for k in range(good, goes + 1))
        low, high = (p, high) if luck < 1 - sure else (low, p)
    return low


def count(rows):
    """Good goes overall and by trouble; the misses by reason."""
    by = {n: [r["why"] is None for r in rows if n in r["troubles"]] for n in TROUBLES}
    by["none"] = [r["why"] is None for r in rows if not r["troubles"]]
    good = [r for r in rows if r["why"] is None]
    return dict(
        goes=len(rows),
        good=len(good),
        rate=len(good) / len(rows),
        at_least=at_least(len(good), len(rows)),
        off_mm=float(np.mean([r["off_mm"] for r in good])) if good else None,
        seconds=float(np.mean([r["seconds"] for r in good])) if good else None,
        by_trouble={n: f"{sum(v)}/{len(v)}" for n, v in by.items() if v},
        reasons=dict(Counter(reason(r["why"]) for r in rows if r["why"]).most_common()),
    )


def reason(why):
    """The reason without its numbers."""
    return " ".join(w for w in why.split() if not any(c.isdigit() for c in w))


def compare(old, new):
    """Go by go on the same seeds: what the new program saves and what it spoils, and the chance of at least that many
    saves if both were equally good (exact sign test)."""
    require([r["seed"] for r in old] == [r["seed"] for r in new], "other seeds")
    saves = sum(a["why"] is not None and b["why"] is None for a, b in zip(old, new))
    spoils = sum(a["why"] is None and b["why"] is not None for a, b in zip(old, new))
    n = saves + spoils
    return dict(saves=saves, spoils=spoils, p=sum(comb(n, k) for k in range(saves, n + 1)) / 2**n)


def main():
    from . import measured
    from . import servo as servos
    from .program import check

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("program", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--servo", type=Path, required=True)
    p.add_argument("--measured", type=Path, required=True)
    p.add_argument("--scene", type=Path, default=Path("runs/piper/bundle/scene.usda"))
    p.add_argument("--worlds", choices=["station", "stress"], default="station")
    a = p.parse_args()
    program = check(load(a.program))
    worlds = SETS[{"station": "station", "stress": "dev"}[a.worlds]]
    rows = goes(program, measured.read(a.measured), a.scene, servos.read(a.servo), **worlds)
    a.out.mkdir(parents=True, exist_ok=False)
    pins = dict(program=sha(a.program), measured=sha(a.measured / "measured.json"), servo=sha(a.servo / "servo.json"))
    summary = dict(count(rows), worlds=a.worlds, pins=pins, simulation_only=True)
    dump(a.out / "result.json", summary)
    (a.out / "goes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
