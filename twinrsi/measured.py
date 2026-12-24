"""One file with all that was measured about the station: best value, spread, source. The twin draws its worlds from it.

    twin calibrate examples/calibration.json runs/measured01 --servo runs/servo03 --landing runs/landing03

What goes in                                            what the twin gets from it
  wrist pictures of a board      (geometry.py)            how far the top cameras and the arm disagree, at tray and spout
  real cups set down             (landing.py)             the same, measured in the task itself
  sealed logs whose exam is over (servo.py)               how much the arm's response differs from one recording to another
  recordings of real runs        (recorder.py)            the same, for the program that will really run
  numbers read off by hand       (calibration.json)       the cup's height, the scatter of the cameras

A spread here says what the next run may be like, with the few measurements there are, not how well an average is known.
Ranges nobody measured are kept apart under "assumed". The twin draws one station per go from all of it at once, so errors
with a common cause stay together.
"""

import argparse
from pathlib import Path
import numpy as np
from . import geometry, recorder, rollouts, servo
from .common import dump, load, require, sha

NAMES = ("delay_s", "ln_tau", "ln_accel")
PLACES = ("tray_x", "tray_y", "spout_x", "spout_y")
INSIDE = {2: 4.605, 3: 6.251}  # that many squared standard normal numbers add up to less than this in 90 % of cases


def few(n):
    """A spread seen in n measurements has to grow by this much to hold 90 % of the next ones (Student's t)."""
    from scipy.stats import norm, t

    return float(t.ppf(0.95, n - 1) / norm.ppf(0.95))


def response(x):
    """Delay, time constant, acceleration -> numbers that vary evenly: seconds, and logarithms of what is always positive."""
    x = np.asarray(x, float)
    return np.concatenate([x[..., :1], np.log(x[..., 1:3])], -1)


# ---- the arm's response ---------------------------------------------------------------------------------------------
def scatter(pairs):
    """What differs between recordings, and what one recording cannot tell. ``pairs`` (logs, 2, 3): the same numbers from the
    first and the second half of each. Only what both halves agree on is a property of the recording."""
    pairs = np.asarray(pairs, float)
    a, b = (pairs - pairs.mean((0, 1))).swapaxes(0, 1)
    n = len(pairs) - 1
    common = (a.T @ b + b.T @ a) / (2 * n)
    w, u = np.linalg.eigh(common)
    return (u * np.maximum(w, 0)) @ u.T, (a - b).T @ (a - b) / (4 * n)


def servo_spread(spec, here, model):
    pairs, source = [], []
    for batch in spec["logs"]:
        settings, rows = rollouts.practice((here / batch).resolve())  # refuses a batch that is still sealed
        require(settings == model["settings"], f"{batch}: other control settings")
        pairs += list(servo.estimates(rows, settings, model))
        source.append(sha((here / batch).resolve() / "manifest.json"))
    for file in spec.get("recordings", []):
        pairs.append(recorder.estimates(recorder.read_log((here / file).resolve()), model))
        source.append(sha((here / file).resolve()))
    require(len(pairs) >= 10, "at least 10 recordings in which the arm moves are needed")
    pairs = response(np.array(pairs))
    between, within = scatter(pairs)
    off = pairs.mean(1) - pairs.mean((0, 1))
    steps = [servo.STEP, servo.STEP / model["tau_s"][0], np.radians(20) / model["accel_rad_s2"][0]]
    grid = np.diag(np.square(steps)) / 12  # candidates come in steps (servo.NEAR); nothing is known better than that
    far = np.einsum("ki,ij,kj->k", off, np.linalg.inv(between + within + grid), off)
    wide = max(float(np.quantile(far, 0.9)) / INSIDE[3], 1.0)
    best = response([model[k][0] for k in servo.KEYS])
    return dict(names=NAMES, best=best.tolist(), cov=(wide * between).tolist(), one_log_cov=(wide * (within + grid)).tolist(),
                limit=INSIDE[3], logs=len(pairs), logs_mean_minus_best=(pairs.mean((0, 1)) - best).tolist(),
                inside_90=float(np.mean(far < INSIDE[3])), widened_by=float(np.sqrt(wide)), model=model, from_sha256=source)  # fmt: skip


# ---- cameras against arm --------------------------------------------------------------------------------------------
def combine(mean, cov, ways, miss):
    """Board pictures and real landings together. ``mean``, ``cov``: disagreement at (tray, spout) from the pictures alone, mm.
    ``ways``: the gripper's level direction at tray and spout. ``miss`` (runs, 2): where the cameras saw the cup minus where
    the twin put it.

    The closing fingers centre the cup sideways; along the gripper it stays where it stood. So a landing is off by the
    disagreement at the spout, less the part of the one at the tray that lies along the gripper."""
    grasp, put = ways
    h = np.hstack([-np.outer(put, grasp), np.eye(2)])
    n = len(miss)
    require(n >= 3, "at least three real landings are needed")
    run = few(n) ** 2 * np.diag(miss.var(0, ddof=1))
    d = miss.mean(0) - h @ mean
    far = float(d @ np.linalg.solve(h @ cov @ h.T + run * (1 + 1 / n), d))
    wide = max(far / INSIDE[2], 1.0)  # two ways to measure one thing: if they contradict each other, trust the pictures less
    cov = wide * cov
    gain = cov @ h.T @ np.linalg.inv(h @ cov @ h.T + run / n)
    out = cov - gain @ h @ cov
    out[2:, 2:] += run  # and the next run is not the average one
    return mean + gain @ d, (out + out.T) / 2, dict(
        landing_from_pictures_mm=(h @ mean).tolist(), landing_seen_mm=miss.mean(0).tolist(), landings=n,
        far=far, limit=INSIDE[2], agree=far < INSIDE[2], widened_by=float(np.sqrt(wide)),
    )  # fmt: skip


def place_error(spec, here, landing):
    arm = geometry.drawing((here / spec["arm"]).resolve())
    folder, cameras = ((here / spec[k]).resolve() for k in ("views", "cameras"))
    views = geometry.read_views(folder, spec["board"])
    camera, board, believed = geometry.start_values(folder, cameras, spec["board"])
    fit, report = geometry.calibrate(arm, views, camera, board)
    book = (here / spec["landing"]).resolve()
    runs = load(book)
    plans = [load((book.parent / runs["program"] / r).resolve() / "plan_to_A.json") for r in runs["runs"]]
    q = np.mean([geometry.postures(p) for p in plans], 0)  # joints at the grasp and at the release
    mean, cov = geometry.disagreement(fit, believed, [(x, geometry.tool(arm, x)) for x in q])
    require([r["run"] for r in landing["runs"]] == [Path(r).name for r in runs["runs"]], "landing: other runs")
    miss = np.array([r["miss_mm"]["twin"] for r in landing["runs"]])
    ways = [geometry.approach(arm, x) for x in q]
    both, spread, duel = combine(1000 * mean, 1e6 * cov, ways, miss)
    # what the top cameras report -> where it is, in the arm's base frame; for the station to use
    report["cameras_true_from_reported"] = (fit.parts(fit.x)[1] @ geometry.inverse(believed)).tolist()
    source = [sha(folder / "views.json"), sha(cameras)]
    return dict(names=PLACES, mean=both.tolist(), cov=spread.tolist(), pictures_alone=dict(mean=(1000 * mean).tolist(),
                cov=(1e6 * cov).tolist()), check=duel, from_sha256=source), report  # fmt: skip


def cup(spec, landing):
    """The cup's width at the height it is taken: half of what the real fingers touched, less what the twin's touch adds."""
    real, twin = (np.array([r["touch_mm"][k] for r in landing["runs"]], float) for k in ("real", "twin"))
    from .bench import World

    return dict(rim_mm=dict(mean=float(1000 * World.rim + (real.mean() - twin.mean()) / 2), runs=len(real),
                            sigma=float(few(len(real)) * real.std(ddof=1) / 2)), **spec["by_hand"])  # fmt: skip


def calibrate(spec, out, servo_folder, landing_folder):
    cfg, here = load(spec), spec.resolve().parent
    model, landing = servo.read(servo_folder), load(landing_folder / "result.json")
    require(landing["servo_sha256"] == sha(servo_folder / "servo.json"), "the landing used another servo")
    out.mkdir(parents=True, exist_ok=False)
    place, geometry_report = place_error(cfg, here, landing)
    result = dict(
        place_error_mm=place,
        servo=servo_spread(cfg, here, model),
        cup=cup(cfg, landing),
        assumed=cfg["assumed"],
        geometry=geometry_report,
        pins=dict(spec=sha(spec), servo=sha(servo_folder / "servo.json"), landing=sha(landing_folder / "result.json")),
        simulation_only=True,
    )
    dump(out / "measured.json", result)
    print(describe(result))
    return result


def read(folder):
    return load(Path(folder) / "measured.json")


def describe(m):
    """The file in a few lines."""
    place, arm, g = m["place_error_mm"], m["servo"], m["geometry"]
    sigma, best = np.sqrt(np.diag(place["cov"])), arm["best"]
    late, slow, hard = np.sqrt(np.diag(arm["cov"]))
    lines = [f"board: {g['pictures']} pictures, {g['model']}; unseen ones within 90 %: {g['inside_90']['this']:.2f}"
             f" (corners taken as independent: {g['inside_90']['corners_independent']:.2f})"]  # fmt: skip
    for i, name in enumerate(("tray", "spout")):
        x, y = place["mean"][2 * i : 2 * i + 2]
        lines.append(f"cameras against arm, {name}: {x:+.1f} +- {sigma[2 * i]:.1f}, {y:+.1f} +- {sigma[2 * i + 1]:.1f} mm")
    lines.append(f"arm: delay {1000 * best[0]:.0f} +- {1000 * late:.1f} ms, time constant {1000 * np.exp(best[1]):.0f} ms +- {100 * slow:.0f} %,"
                 f" acceleration {np.degrees(np.exp(best[2])):.0f} deg/s2 +- {100 * hard:.0f} % ({arm['logs']} recordings)")  # fmt: skip
    return "\n".join(lines)


# ---- a station for one go -------------------------------------------------------------------------------------------
def draw(m, r):
    """bench.World settings of one go. ``r``: a numpy Generator."""

    def joint(mean, cov):
        cov = np.asarray(cov, float)
        floor = 1e-9 * np.trace(cov) + 1e-15  # directions without any spread are allowed
        return np.asarray(mean) + np.linalg.cholesky(cov + floor * np.eye(len(cov))) @ r.normal(size=len(cov))

    place = joint(m["place_error_mm"]["mean"], m["place_error_mm"]["cov"]) / 1000
    late, slow, hard = joint(np.zeros(3), m["servo"]["cov"])
    c, a = m["cup"], m["assumed"]
    return dict(
        tray_bias=tuple(place[:2].tolist()),
        camera_bias=tuple(place[2:].tolist()),
        camera_noise=c["camera_noise_mm"]["sigma"] / 1000,
        delay_s=float(late),
        tau_x=float(np.exp(slow)),
        accel_x=float(np.exp(hard)),
        rim=float(r.normal(c["rim_mm"]["mean"], c["rim_mm"]["sigma"])) / 1000,
        height=float(r.uniform(*c["height_mm"]["range"])) / 1000,
        mass=float(r.uniform(*a["cup_mass_g"])) / 1000,
        grip_mu=float(r.uniform(*a["grip_friction"])),
        stand_mu=float(r.uniform(*a["stand_friction"])),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--servo", type=Path, required=True)
    p.add_argument("--landing", type=Path, required=True)
    a = p.parse_args()
    calibrate(a.spec, a.out, a.servo, a.landing)
