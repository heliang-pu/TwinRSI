"""The same program with the same plan on the real station and in the twin: where does the cup end up?

    twin landing examples/coffee-landing.json runs/landing03 --servo runs/servo03

The twin gets what the real run was given, the cup position the top cameras reported and the saved plan, and runs the live
program itself. Compared with where the cameras saw the cup afterwards, three predictions are scored: the point the gripper
was sent to, the twin as it is, and the twin with the average miss of the *other* runs taken off. That average is a property
of the station (cameras against arm between the two places); measured.py puts it together with the board pictures.
"""

import argparse
import re
from pathlib import Path
import numpy as np
from .common import dump, load, sha
from . import servo


def real_run(folder):
    """What the live program logged on the outbound trip: seconds of every message since the first, the touch in mm."""
    rows = []
    for line in (folder / "log.txt").read_text().splitlines():
        m = re.match(r"(\d\d):(\d\d):(\d\d)\s+(\S.*)", line)
        if m:
            h, minute, s, text = m.groups()
            rows.append((3600 * int(h) + 60 * int(minute) + int(s), text))
    return rows


def _match(real, twin):
    """Times (s) of the messages both runs printed, counted from the arrival in front of the cup."""
    start = next(i for i, (_, text) in enumerate(real) if text.startswith("到取杯前位置"))
    pairs, i = [], start
    for t, text in twin:
        key = text.split("：")[0]
        j = next((j for j in range(i, len(real)) if real[j][1].startswith(key)), None)
        if j is not None and real[j][0] - real[start][0] < 60:
            pairs.append((key, t, real[j][0]))
            i = j + 1
    t0 = next(t for t, text in twin if text.startswith("to the cup"))
    return [(key, round(t - t0, 2), s - real[start][0]) for key, t, s in pairs]


def touch(lines):
    text = next((x for _, x in lines if x.startswith("夹住")), None)
    return float(re.search(r"在 ([\d.]+) mm", text).group(1)) if text else None


def measure(spec, out, servo_folder):
    from . import bench, live  # needs MuJoCo

    cfg, here = load(spec), spec.resolve().parent
    program = live.Program((here / cfg["program"]).resolve())
    b = bench.Bench((here / cfg["scene"]).resolve(), servo.read(servo_folder))
    rows = []
    for name in cfg["runs"]:
        folder = (here / cfg["program"] / name).resolve()
        saved, real = load(folder / "plan_to_A.json"), real_run(folder)
        start = load(folder / "cup_B_top.json")["axis_xy_left_m"]
        b.reset(bench.World(cup_xy=tuple(start)), program.park)
        said = program.run(b, saved)
        at, tilt = b.truth()
        rows.append(
            dict(run=folder.name, start=start, sent_to=saved["cup"]["a_xy"], twin=at[:2].tolist(), tilt_deg=tilt,
                 seen=load(folder / "cup_A_seen.json"), touch_mm=dict(twin=touch(said), real=touch(real)),
                 times_s=_match(real, said), bumps={" / ".join(k): v for k, v in b.bumps.items()})  # fmt: skip
        )
    seen, twin, sent = (np.array([r[k] for r in rows]) * 1000 for k in ("seen", "twin", "sent_to"))
    miss = seen - twin
    others = np.array([np.delete(miss, i, 0).mean(0) for i in range(len(rows))])
    errors = dict(sent_to=seen - sent, twin=miss, calibrated=miss - others)
    for i, r in enumerate(rows):
        r["miss_mm"] = {k: e[i].tolist() for k, e in errors.items()}
    size = {k: np.linalg.norm(e, axis=1) for k, e in errors.items()}
    result = dict(
        runs=rows,
        excluded=cfg.get("excluded", {}),
        error_mm={k: dict(mean=float(d.mean()), max=float(d.max())) for k, d in size.items()},
        camera_error_mm=dict(mean=miss.mean(0).tolist(), spread=miss.std(0, ddof=1).tolist()),
        servo_sha256=sha(servo_folder / "servo.json"),
        simulation_only=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "result.json", result)
    print("mm off            sent to     twin   calibrated on the other runs    touch real/twin mm")
    for i, r in enumerate(rows):
        print(f"{r['run']}  {size['sent_to'][i]:6.1f}  {size['twin'][i]:6.1f}  {size['calibrated'][i]:6.1f}"
              f"{r['touch_mm']['real']:32.1f}/{r['touch_mm']['twin']:.1f}")  # fmt: skip
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--servo", type=Path, required=True)
    a = p.parse_args()
    measure(a.spec, a.out, a.servo)
