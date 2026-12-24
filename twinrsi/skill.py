"""Carries out a cup program (program.py) on the twin.

While it runs the program knows only what the real station would tell it: the cup position the top cameras report, the
encoder and the gripper reading. The motions are those of the live program: straight lines and joint moves with a smooth
start and stop, 50 targets a second, the same limits and the same way of closing on the cup.
"""

from collections import Counter
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from .bench import OPEN, SIDE, SPOUT_SEEN, TICK, TOOL

HEADING_A = np.radians(-17.0)  # the way in under the spout
HEADINGS_B = np.radians([-15, 0, 15, -30, 30])  # ways to take the cup, as the live planner tries them
JOINT_TOP, TURN_TOP = np.radians(105), 0.6  # rad/s
LONGEST = 90.0  # s, a go that takes longer is given up
GUIDED = np.radians([-54.8, 127.0, -61.5, -48.0, -54.5, 12.6])  # the arm posture that fits under the spout
PARK = np.radians([-3.35, 1.23, -7.2, -6.52, 8.99, 3.97])
TRAY_Z, PLATE_Z = 0.015, 0.017  # as measured on 2026-12-21


class Stopped(Exception):
    """The program gave up at a step; the text is what its log would say."""


def _way(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def _smooth(n):
    t = np.arange(1, n + 1) / n
    return 10 * t**3 - 15 * t**4 + 6 * t**5


class Kinematics:
    """The arm as the program believes it to be: the drawing, no sag."""

    def __init__(self, bench):
        self.m, self.d = bench.m, mj.MjData(bench.m)
        self.joints, self.base = bench.arm, bench.base
        self.hand = bench.m.body(SIDE + "_gripper_base").id
        self.lower, self.upper = bench.lower, bench.upper
        self.jp, self.jr = np.zeros((3, bench.m.nv)), np.zeros((3, bench.m.nv))

    def pose(self, q):
        self.d.qpos[self.joints] = q
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        r = self.d.xmat[self.hand].reshape(3, 3)
        return self.d.xpos[self.hand] + TOOL * r[:, 2] - self.base, r

    def solve(self, point, angle, pitch, q):
        """Joints near ``q`` that put the tool point at ``point``, looking along ``angle`` and ``pitch`` down; else None."""
        z = np.cos(pitch) * _way(angle) - [0, 0, np.sin(pitch)]
        y = np.cross([0, 0, 1.0], z)  # the gripper's own y axis: the way its fingers close
        y /= np.linalg.norm(y)
        want, q = np.column_stack([np.cross(y, z), y, z]), np.array(q, float)
        for _ in range(25):
            at, r = self.pose(q)
            turn = 0.5 * sum(np.cross(r[:, i], want[:, i]) for i in range(3))
            e = np.r_[point - at, turn]
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(turn) < 1e-3:
                return q
            mj.mj_jac(self.m, self.d, self.jp, self.jr, at + self.base, self.hand)
            j = np.vstack([self.jp, self.jr])[:, self.joints]
            q = np.clip(q + np.clip(j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), e), -0.3, 0.3), self.lower, self.upper)
        return None

    def room(self, q):
        return float(np.minimum(q - self.lower, self.upper - q).min())

    def table(self, a, b, pitch, q, step):
        """Joints along the straight way between two (point, angle) stops, or None where it leaves the arm's reach."""
        (p0, h0), (p1, h1) = a, b
        n = max(int(np.ceil(np.linalg.norm(p1 - p0) / step)), int(np.ceil(np.degrees(abs(h1 - h0)) / (500 * step))), 6)
        out = [np.asarray(q, float)]
        for x in np.arange(1, n + 1) / n:
            new = self.solve(p0 + x * (p1 - p0), h0 + x * (h1 - h0), pitch, out[-1])
            if new is None or np.abs(new - out[-1]).max() > np.radians(9 * step / 0.003):
                return None
            out.append(new)
        return np.array(out)


class Run:
    """One go of a program on the bench. ``log`` is what the real program could print too."""

    def __init__(self, bench, kin, program):
        self.b, self.kin, self.steps, self.log = bench, kin, program["steps"], []
        self.sent, self.exit, self.touch, self.held, self.at = bench.joints(), None, None, None, None

    def go(self):
        tries, i = Counter(), 0
        while i < len(self.steps):
            step = self.steps[i]
            try:
                getattr(self, "_" + step["do"])(**{k: v for k, v in step.items() if k not in ("do", "retry")})
                i += 1
            except Stopped as why:
                self._say(step["do"], failed=str(why))
                tries[i] += 1
                if tries[i] > step.get("retry", {}).get("times", 0):
                    return step["do"], str(why)
                back = step["retry"]["from"]
                try:
                    if back in ("look", "check_place", "adjust") or (back == "reach" and step["do"] != "reach"):
                        self._back_off()  # these start with the arm at home
                    elif str(why).startswith("the arm"):
                        self._hold()  # nothing is wrong with the cup: stand still, then go on from here
                except Stopped as again:
                    return step["do"], f"{why}, then {again}"
                i = next(k for k, s in enumerate(self.steps) if s["do"] == back)
        return None, None

    def _say(self, step, **what):
        self.log.append(dict(t=round(self.b.t, 2), step=step, **what))

    # ---- moving ---------------------------------------------------------------------------------------------------
    def _follow(self, path, settle=False):
        for k, q in enumerate(path):
            self.b.tick(q)
            self.sent = q
            if k % 5 == 4 and np.abs(self.b.joints() - q).max() > 0.3:
                raise Stopped("the arm fell far behind")
            if self.b.t > LONGEST:
                raise Stopped("it took too long")
        end = self.b.t + 3
        while settle and np.abs(self.b.joints() - self.sent).max() > 0.006:
            if self.b.t > end:
                raise Stopped("the arm did not arrive")
            self.b.tick(self.sent)

    def _joint_move(self, q, move):
        n = max(int(np.ceil(max(float(np.abs(q - self.sent).max()) / move, 0.12) / TICK)), 2)
        self._follow(self.sent + _smooth(n)[:, None] * (q - self.sent), settle=True)

    def _hold(self):
        """Stop where the arm is; the next move starts there."""
        for _ in range(2):  # it still runs on a little after the first
            self.sent = self.b.joints()
            for _ in range(15):
                self.b.tick(self.sent)
        point, r = self.kin.pose(self.sent)
        self.at = (point, float(np.arctan2(r[1, 2], r[0, 2])))

    def _line(self, to, speed, settle=False):
        """Straight on to a (point, angle) stop, as smooth and as slow as the joints need it."""
        table = self.kin.table(self.at, to, self.pitch, self.sent, 0.003)
        if table is None:
            raise Stopped("out of reach")
        curve = CubicSpline(np.linspace(0, 1, len(table)), table)
        seconds = max(np.linalg.norm(to[0] - self.at[0]) / speed, abs(to[1] - self.at[1]) / TURN_TOP, 0.4)
        for _ in range(4):
            n = max(int(np.ceil(seconds / TICK)), 2)
            path = curve(_smooth(n))
            peak = np.abs(np.diff(np.vstack([table[:1], path]), axis=0)).max() / TICK
            if peak <= JOINT_TOP:
                break
            seconds *= 1.02 * peak / JOINT_TOP
        self._follow(path, settle)
        self.at = to

    def _grip(self, width, force, seconds):
        self.b.grip(width, force)
        self.b.advance(0.1 + seconds)  # the real call repeats its message for 0.1 s

    def _back_off(self):
        """Unless the arm is at home: let go, straight back out, home."""
        if np.abs(self.sent - PARK).max() < 0.01:
            return
        self._hold()
        self._grip(OPEN, 1.5, 0.4)
        for last in (False, False, True):
            try:
                if self.exit is not None:
                    self._line(self.exit, 0.10)
                    self.exit = None
                return self._home(0.6)
            except Stopped as why:
                if last or not str(why).startswith("the arm"):
                    raise
                self._hold()

    # ---- the steps ------------------------------------------------------------------------------------------------
    def _pictures(self, n):
        seen = []
        for _ in range(int(n)):
            self.b.advance(0.1)
            at = self.b.look()
            if at is not None:
                seen.append(at)
        if 2 * len(seen) < n or not seen:
            raise Stopped("no cup in the pictures")
        return np.median(seen, 0)

    def _look(self, pictures):
        self.cup = self._pictures(pictures)
        self._say("look", cup_mm=(self.cup * 1000).round(1).tolist())

    def _number(self, kind, name):
        return next(s[name] for s in self.steps if s["do"] == kind)

    def _ways(self, pitch_deg, steepest_deg, back_mm, pre_mm, up_mm):
        """Ways to take the cup: (joint margin, heading, grasp point, point in front, joints there), the best heading first.
        The flattest grasp that can be reached; a cup close to the base is taken from nearer, higher up and steeper."""
        front, gap, lift = (self._number(*x) / 1000 for x in (("carry", "front_mm"), ("carry", "gap_mm"), ("lift", "up_mm")))
        shapes = [(p, up_mm, pre_mm) for p in np.arange(pitch_deg, max(steepest_deg, pitch_deg) + 0.1)]
        last = shapes[-1][0]
        shapes += [(last, up_mm, 60), (last, up_mm + 8, 60), (last + 1, up_mm + 8, 60), (last + 2, up_mm + 8, 60)]
        for pitch, up, pre in shapes:
            self.pitch, self.up, found = np.radians(pitch), up / 1000, []
            inside = np.r_[self._target(), PLATE_Z + gap + self.up]
            before = inside - front * _way(HEADING_A)
            q0 = self.kin.solve(inside, HEADING_A, self.pitch, GUIDED)  # the arm has to fit in under the spout ...
            for h in HEADINGS_B:
                at = np.r_[self.cup - back_mm / 1000 * _way(h)[:2], TRAY_Z + self.up]
                above = at + [0, 0, lift]
                near = at - pre / 1000 * (np.cos(self.pitch) * _way(h) - [0, 0, np.sin(self.pitch)])
                stops = [(inside, HEADING_A), (before, HEADING_A), (np.r_[before[:2], max(above[2], before[2])], HEADING_A),
                         (above, h), (at, h), (near, h)]  # fmt: skip
                q, room = q0, 9.0
                for a, z in zip(stops, stops[1:]):  # ... so go the whole way backwards from there
                    table = None if q is None else self.kin.table(a, z, self.pitch, q, 0.015)
                    q = None if table is None else table[-1]
                    if q is not None and z[0] is not above and z[1] == h:
                        room = min(room, self.kin.room(q))
                if q is not None and room > np.radians(2.5):
                    found.append((room, h, at, near, q))
            if found:
                return sorted(found, key=lambda x: -x[0])
        raise Stopped("the cup is out of reach")

    def _reach(self, pitch_deg, steepest_deg, back_mm, pre_mm, up_mm, speed, move):
        self.back = self.held = back_mm / 1000  # until the grasp tells better
        _, h, at, near, q = self._ways(pitch_deg, steepest_deg, back_mm, pre_mm, up_mm)[0]
        self._grip(OPEN, 1.5, 0.1)
        self._joint_move(q, move)
        self.exit = self.at = (near, h)
        self._line((at, h), speed, settle=True)
        self._say("reach", heading_deg=round(float(np.degrees(h))), pitch_deg=round(float(np.degrees(self.pitch))))

    def _close(self, wider_mm, force_n, lag_mm, squeeze_mm, slow_s, hold_s, floor_mm):
        """1 mm at a time until the fingers stay behind what they are told, then a little more."""
        target, lag, floor = 0.0625 + wider_mm / 1000, lag_mm / 1000, floor_mm / 1000
        self._grip(target, force_n, 0.35)
        while True:
            reading = self.b.width()
            if reading - target >= lag:  # slow fingers, or the cup? look again
                self.b.advance(0.2)
                reading = self.b.width()
            if reading - target >= lag:
                break
            if target <= floor:
                self._grip(OPEN, force_n, 0.5)
                raise Stopped("closed without touching a cup")
            target -= 0.001
            self._grip(target, force_n, slow_s)
        self.touch, self.force = reading, force_n
        self._grip(max(reading - squeeze_mm / 1000, floor), force_n, hold_s)
        # the pads push the cup to the middle between them; along the fingers it stays where it was
        along = _way(self.at[1])[:2]
        self.held = float((self.cup - self.at[0][:2]) @ along)
        self._say("close", touch_mm=round(reading * 1000, 1), reading_mm=round(self.b.width() * 1000, 1))

    def _check_open(self, within_mm):
        reading, goal = self.b.width() * 1000, self.opened * 1000
        self._say("check_open", reading_mm=round(reading, 1))
        if reading < goal - within_mm:
            raise Stopped(f"gripper reads {reading:.1f} mm, told {goal:.1f}: it did not open")

    def _check_grip(self, lost_mm):
        """A cup keeps the fingers apart: about 1.5 mm closer than at the touch on real grasps. Without one they go on to
        their target."""
        reading, touch = self.b.width() * 1000, self.touch * 1000
        self._say("check_grip", reading_mm=round(reading, 1))
        if reading < touch - lost_mm:
            raise Stopped(f"gripper reads {reading:.1f} mm, {touch:.1f} at the touch: nothing in it")

    def _lift(self, up_mm, speed):
        (p, h) = self.at
        self._line((np.r_[p[:2], TRAY_Z + self.up + up_mm / 1000], h), speed)
        self.exit = None

    def _carry(self, front_mm, gap_mm, speed):
        z = PLATE_Z + gap_mm / 1000 + self.up
        inside = self._target()
        before = np.r_[inside - front_mm / 1000 * _way(HEADING_A)[:2], z]
        self._line((np.r_[before[:2], max(self.at[0][2], z)], HEADING_A), speed)
        self._line((before, HEADING_A), speed)

    def _target(self):
        """Where the tool point has to go so that the cup (or the tool) ends up under the spout."""
        s = next(s for s in self.steps if s["do"] == "insert")
        aim = np.array(SPOUT_SEEN) + np.array([s["dx_mm"], s["dy_mm"]]) / 1000
        return aim - (self.held * _way(HEADING_A)[:2] if s["aim"] == "cup" else 0)

    def _insert(self, dx_mm, dy_mm, aim, speed):
        self.exit = self.exit or self.at
        self.put = self._target()
        self._line((np.r_[self.put, self.exit[0][2]], HEADING_A), speed)

    def _lower(self, gap_mm, speed):
        self._line((np.r_[self.at[0][:2], PLATE_Z + gap_mm / 1000 + self.up], HEADING_A), speed, settle=True)

    def _release(self, wider_mm, slow_s, hold_s):
        goal = self.opened = min(self.touch + wider_mm / 1000, OPEN)
        if slow_s:
            for width in np.arange(self.b.width() + 0.001, goal, 0.001):
                self._grip(width, self.force, slow_s)
        self._grip(goal, self.force, hold_s)

    def _leave(self, speed):
        self._line((np.r_[self.exit[0][:2], self.at[0][2]], HEADING_A), speed)
        self.exit = None

    def _home(self, move):
        self._joint_move(PARK, move)
        self.b.grip(OPEN, 1.5)
        self.at = self.exit = None

    def _miss(self, pictures):
        off = np.array(SPOUT_SEEN) - self._pictures(pictures)
        self._say("placed", off_mm=(off * 1000).round(1).tolist())
        return off

    def _check_place(self, pictures, within_mm):
        off = np.linalg.norm(self._miss(pictures)) * 1000
        if off > within_mm:
            raise Stopped(f"the cup stands {off:.0f} mm beside the spout")

    def _adjust(self, pictures, within_mm, times):
        """Look; if the cup is off, take it again where it stands and set it down where it belongs."""
        numbers = {s["do"]: {k: v for k, v in s.items() if k not in ("do", "retry")} for s in self.steps}
        way = _way(HEADING_A)[:2]
        side = np.array([-way[1], way[0]])
        for _ in range(int(times)):
            off = self._miss(pictures)
            if np.linalg.norm(off) * 1000 <= within_mm:
                return
            spout = self.put + self.held * way  # where this program takes the spout to be, in the arm's own frame
            height = PLATE_Z + self.up
            grasp = np.r_[spout - off - self.back * way, height]
            front = np.r_[grasp[:2] - numbers["carry"]["front_mm"] / 1000 * way, height]
            q = self.kin.solve(front, HEADING_A, self.pitch, GUIDED)
            if q is None:
                raise Stopped("out of reach")
            self._grip(OPEN, 1.5, 0.1)
            self._joint_move(q, numbers["reach"]["move"])
            self.exit = self.at = (front, HEADING_A)
            self._line((grasp, HEADING_A), numbers["reach"]["speed"], settle=True)
            self.cup, before = grasp[:2] + self.back * way, self.held
            self._close(**numbers["close"])
            # sideways the jaws hold the cup as they did the first time, so correct what was seen; along the way in, the
            # cup now sits self.back in front of the tool
            self.put = self.put + (off @ side) * side + (before - self.held) * way
            up, slow = height + numbers["carry"]["gap_mm"] / 1000, numbers["insert"]["speed"]
            self._line((np.r_[grasp[:2], up], HEADING_A), slow)
            self._line((np.r_[self.put, up], HEADING_A), slow)
            self._lower(**numbers["lower"])
            self._release(**numbers["release"])
            self._leave(**numbers["leave"])
            self._home(numbers["home"]["move"])
