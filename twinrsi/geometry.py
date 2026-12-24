"""Where the arm and the top cameras really are, from wrist pictures of one board, and how far that can be trusted.

The wrist camera looks at a board that stays put while the arm takes many postures. Fitted together: the camera's place on the
flange, the board's place in the arm's base frame and, where that predicts unseen pictures clearly better, the zeros of joints
2 to 5 or small errors of every link. The top cameras got their place from the same board, so what the fit says about the board
says how far the cameras and the arm disagree at any other place.

The corners of one picture share the arm's error in that posture. Counting them as independent measurements makes the result
look some hundred times better than it is. So a picture counts as one measurement, the covariance comes from how much whole
pictures disagree, and it is widened until it covers pictures the fit has not seen. These ideas are those of the RoboRAS paper
(arXiv 2612.12589); its code is under a non-commercial licence and is not used here.

Metres and radians. A pose is a 4x4 matrix a_from_b; a small motion is (turn, shift), six numbers.
"""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .common import load, require

PAD = 0.13  # m from the flange to the middle of the finger pads, along the approach
CHI90 = 10.645  # a sum of six squared standard normal numbers stays below this in 90 % of cases
# What may be fitted besides camera and board: sigma of what one expects before looking. Zeros in degrees; links as
# (degrees, millimetres), about what machining and assembly leave.
MODELS = {"camera and board": {}, "joint zeros too": dict(zeros=1.0), "zeros and links too": dict(zeros=1.0, links=(0.1, 0.5))}
CLEARLY = 0.9  # a richer model has to bring the error on unseen pictures below this share of the simpler one's


# ---- poses, for whole batches at once -------------------------------------------------------------------------------
def pose(r, t):
    r, t = np.asarray(r, float), np.asarray(t, float)
    m = np.zeros(np.broadcast_shapes(r.shape[:-2], t.shape[:-1]) + (4, 4))
    m[..., :3, :3], m[..., :3, 3], m[..., 3, 3] = r, t, 1
    return m


def inverse(m):
    r = np.swapaxes(m[..., :3, :3], -1, -2)
    return pose(r, -(r @ m[..., :3, 3, None])[..., 0])


def turned(w):
    """Rotation matrix of a rotation vector."""
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(np.asarray(w, float), -1, 0)
    o = np.zeros_like(x)
    k = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    return np.eye(3) + np.sinc(a / np.pi) * k + 0.5 * np.sinc(a / 2 / np.pi) ** 2 * k @ k


def turn_of(r):
    """Rotation vector of a rotation matrix; for turns well below 180 degrees."""
    v = 0.5 * np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    s = np.linalg.norm(v, axis=-1)
    a = np.arctan2(s, 0.5 * (np.trace(r, axis1=-2, axis2=-1) - 1))
    return v * np.where(s > 1e-9, a / np.maximum(s, 1e-12), 1.0)[..., None]


def moved(x):
    """The pose of a small motion."""
    return pose(turned(x[..., :3]), x[..., 3:6])


# ---- the arm --------------------------------------------------------------------------------------------------------
def drawing(urdf, joints=6):
    """The fixed poses between the joints, from the arm's URDF: joints named joint1.., each turning about its own z axis."""
    root, out = ET.parse(urdf).getroot(), []
    for i in range(1, joints + 1):
        joint = root.find(f"joint[@name='joint{i}']")
        require(joint is not None and joint.find("axis").get("xyz").split() == ["0", "0", "1"], f"{urdf}: joint{i} about z expected")
        at = joint.find("origin")
        r, p, y = (float(v) for v in at.get("rpy").split())
        turn = turned(np.array([0, 0, y])) @ turned(np.array([0, p, 0])) @ turned(np.array([r, 0, 0]))
        out.append(pose(turn, [float(v) for v in at.get("xyz").split()]))
    return np.array(out)


def flange(arm, q, links=None):
    """base_from_flange for joints q (..., 6); ``links`` (..., 6, 6): a small motion after each fixed pose."""
    q = np.asarray(q, float)
    m = np.eye(4)
    for i in range(len(arm)):
        m = m @ arm[i]
        if links is not None:
            m = m @ moved(links[..., i, :])
        m = m @ pose(turned(np.stack([0 * q[..., i], 0 * q[..., i], q[..., i]], -1)), np.zeros(3))
    return m


def tool(arm, q, links=None):
    """The point between the finger pads."""
    m = flange(arm, q, links)
    return m[..., :3, 3] + PAD * m[..., :3, 2]


def tool_slope(arm, q, h=1e-5):
    """d tool / d q, (3, 6)."""
    d = h * np.eye(len(arm))
    return ((tool(arm, q + d) - tool(arm, q - d)) / (2 * h)).T


# ---- pictures of the board ------------------------------------------------------------------------------------------
@dataclass
class Views:
    q: np.ndarray  # (N, 6) joint readings
    seen: np.ndarray  # (N, 4, 4) camera_from_board, origin in the board's middle
    noise: np.ndarray  # (N, 6, 6) covariance of ``seen`` if corners were independent
    corner_px: float

    def __len__(self):
        return len(self.q)

    def only(self, k):
        return Views(self.q[k], self.seen[k], self.noise[k], self.corner_px)


def middle(board):
    return np.array([(board["columns"] - 1) / 2, (board["rows"] - 1) / 2, 0]) * board["pitch_m"]


def read_views(folder, board):
    """The pictures of one wrist calibration of tablet_tap: views.json has joints and the corners of every other cell,
    summary.json the camera's lens. Needs OpenCV."""
    import cv2

    lens = load(folder / "summary.json")["intrinsics"]
    k = np.array([[lens["fx"], 0, lens["cx"]], [0, lens["fy"], lens["cy"]], [0, 0, 1]])
    bend, wide, high = np.array(lens["dist"]), board["columns"] - 1, board["rows"] - 1
    cells = {r * wide + c: (r, c) for r in range(high) for c in range(wide) if (r + c) % 2 == 0}
    grid = np.array([(c + a, r + b, 0) for _, (r, c) in sorted(cells.items()) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
    points = grid * board["pitch_m"] - middle(board)
    rows, size = [], []
    for v in json.loads((folder / "views.json").read_text()):
        if len(v["markers"]) < len(cells):
            continue
        px = np.concatenate([np.array(v["markers"][str(i)], float) for i in sorted(cells)])
        _, turns, shifts, _ = cv2.solvePnPGeneric(points, px, k, bend, flags=cv2.SOLVEPNP_IPPE)
        w, t = cv2.solvePnPRefineLM(points, px, k, bend, turns[0], shifts[0])
        r = cv2.Rodrigues(w)[0]

        def picture(x):
            return cv2.projectPoints(points, cv2.Rodrigues(r @ turned(x[:3]))[0], t.ravel() + x[3:], k, bend)[0].ravel()

        off = picture(np.zeros(6)) - px.ravel()
        slope = np.stack([(picture(h) - picture(-h)) / 2e-5 for h in 1e-5 * np.eye(6)], 1)
        size.append(np.mean(off**2))
        rows.append((v["q"], pose(r, t.ravel()), np.linalg.inv(slope.T @ slope) * (off @ off) / (len(off) - 6)))
    require(len(rows) >= 12, f"{folder}: at least 12 pictures with the whole board are needed")
    return Views(*(np.array(x) for x in zip(*rows)), corner_px=float(np.sqrt(np.mean(size))))


# ---- the fit --------------------------------------------------------------------------------------------------------
class Fit:
    """x: how far the camera on the flange (6) and the board in the base (6) are from where they were taken to be, zeros of
    joints 2-5 (4), errors of the six links (36)."""

    def __init__(self, arm, camera, board, zeros=0.0, links=None):
        self.arm, self.camera, self.board = arm, camera, board
        sigma = [np.ones(12)]  # camera and board: wherever the pictures say
        if zeros:
            sigma.append(np.full(4, np.radians(zeros)))
        if links:
            sigma.append(np.tile(np.r_[np.full(3, np.radians(links[0])), np.full(3, links[1] / 1000)], 6))
        self.sigma, self.zeros, self.links = np.concatenate(sigma), bool(zeros), bool(links)
        self.prior = np.diag(self.sigma**-2.0)

    def parts(self, x):
        """camera on the flange, board in the base, joint corrections, link errors."""
        dq = np.zeros(x.shape[:-1] + (6,))
        if self.zeros:
            dq[..., 1:5] = x[..., 12:16]
        links = x[..., 16:].reshape(x.shape[:-1] + (6, 6)) if self.links else None
        return self.camera @ moved(x[..., :6]), self.board @ moved(x[..., 6:12]), dq, links

    def off(self, x, views):
        """Predicted against seen place of the board, (..., views, 6): turn, and shift of its middle."""
        camera, board, dq, links = self.parts(x)
        at = flange(self.arm, views.q + dq[..., None, :], None if links is None else links[..., None, :, :])
        want = inverse(at @ camera[..., None, :, :]) @ board[..., None, :, :]
        turn = turn_of(np.swapaxes(views.seen[:, :3, :3], -1, -2) @ want[..., :3, :3])
        return np.concatenate([turn, want[..., :3, 3] - views.seen[:, :3, 3]], -1)

    def slope(self, x, views):
        h = np.minimum(1e-5, 1e-2 * self.sigma)
        return np.moveaxis((self.off(x + np.diag(h), views) - self.off(x - np.diag(h), views)) / (2 * h[:, None, None]), 0, -1)

    def solve(self, views, near=None):
        """Best values, the scatter between pictures (6x6, same in all directions for turns and for shifts) and the covariance
        of the best values. ``near``: a fit to almost the same pictures, to start from."""
        x, s = np.zeros(len(self.sigma)), np.diag([np.radians(0.5) ** 2] * 3 + [0.003**2] * 3)
        if near is not None:
            x, s = near.x, near.scatter
        for _ in range(8 if near is None else 2):
            _, _, a, pull = self._pull(x, views, s)
            x = x - np.linalg.solve(a, pull.sum(0) + self.prior @ x)
            off, g, a, _ = self._pull(x, views, s)
            both = (off.T @ off + np.einsum("kia,ab,kjb->ij", g, np.linalg.inv(a), g, optimize=True)) / len(off)
            s = np.diag(np.r_[np.full(3, np.trace(both[:3, :3]) / 3), np.full(3, np.trace(both[3:, 3:]) / 3)])
        _, _, a, pull = self._pull(x, views, s)
        a = np.linalg.inv(a)
        self.x, self.scatter = x, s
        self.cov = a @ (pull.T @ pull + self.prior) @ a  # from how much whole pictures pull in different directions
        return self

    def _pull(self, x, views, s):
        off, g, w = self.off(x, views), self.slope(x, views), np.linalg.inv(s)
        a = np.einsum("kia,ij,kjb->ab", g, w, g, optimize=True) + self.prior
        return off, g, a, np.einsum("kia,ij,kj->ka", g, w, off, optimize=True)

    def surprise(self, views, alone=None):
        """Squared size of the error on pictures the fit has not seen, in units of what it expects (6 on average).
        ``alone``: the pictures it was fitted to; then the expectation of a fit that trusts every corner."""
        off, g = self.off(self.x, views), self.slope(self.x, views)
        if alone is None:
            cov, extra = self.cov, self.scatter
        else:
            h = self.slope(self.x, alone)
            cov, extra = np.linalg.inv(np.einsum("kia,kij,kjb->ab", h, np.linalg.inv(alone.noise), h) + self.prior), 0
        want = g @ cov @ np.swapaxes(g, -1, -2) + extra + views.noise
        return np.einsum("ki,ki->k", off, np.linalg.solve(want, off[..., None])[..., 0])


def size(off):
    """Typical turn (deg) and shift (mm) of rows of errors."""
    turn, shift = (np.sqrt(np.mean(np.sum(off[:, k] ** 2, 1))) for k in (slice(3), slice(3, 6)))
    return dict(deg=float(np.degrees(turn)), mm=float(1000 * shift))


def left_out(make, views, whole):
    """Every picture predicted by a fit without it: errors, surprise, and the surprise if corners were independent."""
    rows = []
    for k in range(len(views)):
        rest, one = views.only(np.arange(len(views)) != k), views.only([k])
        f = make().solve(rest, near=whole)
        rows.append((f.off(f.x, one)[0], f.surprise(one)[0], f.surprise(one, alone=rest)[0]))
    return tuple(np.array(x) for x in zip(*rows))


def widen(surprise, draws=2000):
    """By how much the covariance's sigma has to grow to cover the unseen pictures: the upper end of what these pictures say
    (95 %), never below 1."""
    pick = np.random.default_rng(0).integers(len(surprise), size=(draws, len(surprise)))
    return float(max(np.quantile(np.sqrt(surprise[pick].mean(1) / 6), 0.95), 1.0))


def calibrate(arm, views, camera, board):
    """The fit to use and a report. The simplest model is kept unless a richer one is clearly better on unseen pictures."""
    best, tried = None, {}
    for name, free in MODELS.items():

        def make():
            return Fit(arm, camera, board, **free)

        whole = make().solve(views)
        off, surprise, naive = left_out(make, views, whole)
        tried[name] = dict(fitted=size(whole.off(whole.x, views)), unseen=size(off))
        clearly = best is None or all(tried[name]["unseen"][k] < CLEARLY * tried[best[0]]["unseen"][k] for k in ("deg", "mm"))
        if clearly:
            best = name, whole, surprise, naive
    name, fit, surprise, naive = best
    fit.kappa = widen(surprise)
    # an error of every joint, new in each posture, that scatters the pictures as much as was seen
    spin = np.radians(tried[name]["unseen"]["deg"]) / np.sqrt(len(arm))
    fit.joint_sigma = float(spin)
    report = dict(
        pictures=len(views),
        corner_px=views.corner_px,
        corners_alone_mm=float(1000 * np.sqrt(np.median(np.trace(views.noise[:, 3:, 3:], axis1=1, axis2=2)))),
        model=name,
        tried=tried,
        inside_90=dict(expected=0.9, this=float(np.mean(surprise < CHI90)), corners_independent=float(np.mean(naive < CHI90))),
        widened_by=fit.kappa,
        joint_error_deg=float(np.degrees(spin)),
        zeros_deg=np.degrees(fit.parts(fit.x)[2]).tolist(),
    )
    return fit, report


# ---- what it means for the twin -------------------------------------------------------------------------------------
def disagreement(fit, believed_board, places):
    """How far the top cameras are off the arm at some places: mean and covariance of (x, y) of each place in turn, metres.

    The twin's arm follows its drawing, so everything the fit found, whatever its cause, is put into the one thing the twin
    can change: what the cameras report minus where the arm finds it. ``believed_board``: where the board was taken to be when
    the top cameras were registered. ``places``: (joints there, point the cameras look at) each."""

    def at(x):
        _, board, dq, links = fit.parts(x)
        cameras = board @ inverse(believed_board)  # true from reported, for whatever the top cameras see
        out = []
        for q, point in places:
            arm = tool(fit.arm, q + dq, links) - tool(fit.arm, q)
            out.append((arm - ((cameras[..., :3, :3] @ point) + cameras[..., :3, 3] - point))[..., :2])
        return np.concatenate(out, -1)

    h = np.minimum(1e-5, 1e-2 * fit.sigma)
    slope = ((at(fit.x + np.diag(h)) - at(fit.x - np.diag(h))) / (2 * h[:, None])).T
    cov = fit.kappa**2 * slope @ fit.cov @ slope.T
    for i, (q, _) in enumerate(places):  # on top, the arm's own error in each posture
        j = tool_slope(fit.arm, q)[:2]
        cov[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] += fit.joint_sigma**2 * j @ j.T
    return at(fit.x), cov


def approach(arm, q):
    """The way the gripper looks at joints q, level."""
    v = flange(arm, q)[:2, 2]
    return v / np.linalg.norm(v)


def postures(plan):
    """Joints at the grasp and at the release of a plan the live planner saved."""
    last, out = None, {}
    for row in plan["rows"]:
        if row["kind"] in ("grasp", "release"):
            out[row["kind"]] = np.array(last, float)
        elif len(row["q"]):
            last = row["q"][-1]
    require(set(out) == {"grasp", "release"}, "the plan has no grasp or no release")
    return out["grasp"], out["release"]


def start_values(folder, cameras, board):
    """Camera on the flange and board in the base as the station's own calibration has them, and the board the top cameras
    were registered with. The board's origin is moved to its middle."""
    own, shift = load(Path(folder) / "summary.json"), pose(np.eye(3), middle(board))
    believed = np.array(load(cameras)["board_in_left_base"]) @ shift
    return np.array(own["camera_in_flange"]), np.array(own["board_in_base"]) @ shift, believed
