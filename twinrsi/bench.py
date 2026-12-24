"""The coffee station in the fast engine: the left arm, one paper cup, the wooden tray it starts on, the machine it goes under.

A program sees what the real station offers: joint and gripper commands, the encoder, the gripper reading and the top
cameras' cup position. ``truth`` and ``bumps`` are for scoring only. Metres and radians in the arm's base frame.
Needs mujoco.
"""

from collections import deque
from dataclasses import dataclass, field
import mujoco as mj
import numpy as np
from .engine import FIXTURE, ARM, LEAD, LOOSE, OTHER, compile_station
from .servo import KEYS, STEP, _speed

SIDE = "left"
TICK = 0.02  # s between two joint targets of the real program
TOOL = 0.123  # m from the gripper's frame to the middle of the pads, along the approach
OPEN = 0.095
FEET, BEAD = 12, 0.0015  # beads under the cup, their radius
MACHINE, SEAT = "/World/Coffee", (0.4109, -0.3348, 0.0219)  # where the USD has the middle of the drip tray, base frame
SPOUT_SEEN = (0.407, -0.330)  # where the top cameras saw a cup that stood right under the spout (2026-12-21)


class Diverged(RuntimeError):
    """The simulation broke down: the go says nothing about the program."""


@dataclass
class World:
    """One trial: where things are and what is wrong with the arm today. The defaults are the measured station."""

    cup_xy: tuple = (0.350, 0.010)
    rim: float = 0.0313  # m, half of the 62.5 mm at which the real fingers touched; the cameras say 31.2
    foot: float = 0.0222
    height: float = 0.0765
    mass: float = 0.010
    grip_mu: float = 0.8
    stand_mu: float = 0.35
    tray_z: float = 0.015
    plate_z: float = 0.017  # as the cameras measured it on 2026-12-21; the USD has 0.0219
    machine_xy: tuple = (0.0, 0.0)  # moved since it was measured
    camera_bias: tuple = (0.0, 0.0)  # what the cameras see under the spout minus where the arm finds it
    tray_bias: tuple = (0.0, 0.0)  # the same at the tray
    camera_noise: float = 0.0  # m, one sigma
    camera_miss: float = 0.0  # probability that a picture shows no cup
    delay_s: float = 0.0  # on top of the measured one
    tau_x: float = 1.0  # today's time constant and acceleration as shares of the measured ones
    accel_x: float = 1.0
    stalls: list = field(default_factory=list)  # (from s, for s): targets sent meanwhile are lost
    droop: float = 0.0  # m the tool hangs lower than the encoder says, at 0.5 m reach
    jaw_bias: float = 0.0  # m, gripper reading minus true opening
    jaw_force: float = 1.0  # share of the commanded grip force that arrives
    jaw_lead: float = 0.0  # m by which one finger stands further out than the other
    cutoff: tuple = ()  # (from s, for s, share): the gripper motor gives way
    stick_s: float = 0.0  # s one pad clings to the cup when the gripper opens


def _dress(spec):
    """The tray and the cup. The cup is compiled a little too large: MuJoCo picks candidate contacts from the boxes it made
    here, so the real sizes, set per trial, must stay inside them."""
    solid = dict(solref=[0.002, 1], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
    tray = spec.worldbody.add_body(name="tray", mocap=True)
    tray.add_geom(name="tray", type=mj.mjtGeom.mjGEOM_BOX, size=[0.10, 0.12, 0.0155],
                  contype=FIXTURE, conaffinity=ARM | OTHER | LOOSE, **solid)  # fmt: skip
    cup = spec.worldbody.add_body(name="cup")
    cup.add_freejoint(name="cup")
    cup.explicitinertial = True
    cup.mass, cup.ipos, cup.inertia, cup.iquat = 0.01, [0, 0, 0.04], [9e-6, 9e-6, 7e-6], [1, 0, 0, 0]
    flags = dict(contype=LOOSE, conaffinity=FIXTURE | ARM | OTHER, condim=4, priority=1, **solid)
    for i in range(4):
        cup.add_geom(name=f"cup{i}", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.035, 0.013, 0], pos=[0, 0, 0.01 + 0.019 * i], **flags)
    for i in range(FEET):  # it stands on a ring of beads: a flat cylinder on a flat box now and then gets a wrong normal
        a = 2 * np.pi * i / FEET
        cup.add_geom(name=f"foot{i}", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.004, 0, 0],
                     pos=[0.021 * np.cos(a), 0.021 * np.sin(a), BEAD], **flags)  # fmt: skip


class Bench:
    def __init__(self, scene, servo, absent=("/World/Observed",)):
        self.station = compile_station(
            scene, sides=(SIDE,), absent=absent, dress=_dress, movable={"machine": MACHINE}, joint_range=servo["range_rad"]
        )
        m = self.m = self.station.model
        self.d = mj.MjData(m)
        self.base = m.body(SIDE + "_arm_base").pos.copy()
        self.hand = m.body(SIDE + "_gripper_base").id
        self.cup_body, self.cup_q = m.body("cup").id, m.joint("cup").qposadr[0]
        self.cup_geoms = [m.geom(f"cup{i}").id for i in range(4)]
        self.feet = [m.geom(f"foot{i}").id for i in range(FEET)]
        self.cup_v = m.joint("cup").dofadr[0]
        self.mocap = {k: int(m.body(k).mocapid[0]) for k in ("tray", "machine")}
        self.wait, self.tau, self.accel = (np.asarray(servo[k][:6], float) for k in KEYS)
        # the top speed was measured at one speed setting; it is taken to be proportional to the setting
        self.top = servo.get("speed_rad_s", np.inf) / servo["settings"]["speed_percent"]
        self.arm, self.fingers = self.station.arm, self.station.fingers
        self.pair = next(i for i in range(m.neq))
        self.lower, self.upper = m.jnt_range[self.arm].T
        self.owner = {}
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            part = m.geom(g).name
            self.owner[g] = "cup" if name == "cup" else "tray" if name == "tray" else "arm" if name.startswith(SIDE) \
                else "plate" if part.endswith("/Tray") else "machine" if name == "machine" else "bench"  # fmt: skip

    # ---- a trial -------------------------------------------------------------------------------------------------
    def reset(self, world, park, seed=0):
        m, d, w = self.m, self.d, world
        self.world, self.rng, self.t, self.owed, self.percent = w, np.random.default_rng(seed), 0.0, 0.0, 60
        self.pace = self.tau * w.tau_x, self.accel * w.accel_x
        mj.mj_resetData(m, d)
        # the cup: beads under the foot, then four rings up to the rim, each as wide as its upper edge
        around = 2 * np.pi * np.arange(FEET) / FEET
        m.geom_pos[self.feet] = np.column_stack(
            [(w.foot - BEAD) * np.cos(around), (w.foot - BEAD) * np.sin(around), np.full(FEET, BEAD)]
        )
        m.geom_size[self.feet, 0] = m.geom_rbound[self.feet] = BEAD
        m.geom_aabb[self.feet] = [0, 0, 0, BEAD, BEAD, BEAD]
        m.geom_friction[self.feet] = [w.stand_mu, 0.003, 0.0001]
        ring = (w.height - BEAD) / 4
        for i, g in enumerate(self.cup_geoms):
            r = w.foot + (w.rim - w.foot) * (i + 1) / 4
            m.geom_size[g] = [r, ring / 2, 0]
            m.geom_pos[g] = [0, 0, BEAD + ring * (i + 0.5)]
            m.geom_rbound[g] = np.hypot(r, ring / 2)
            m.geom_aabb[g] = [0, 0, 0, r, r, ring / 2]
            m.geom_friction[g] = [w.grip_mu, 0.003, 0.0001]
        shell = w.mass * ((w.rim + w.foot) / 2) ** 2
        m.body_mass[self.cup_body] = w.mass
        m.body_ipos[self.cup_body] = [0, 0, 0.5 * w.height]
        m.body_inertia[self.cup_body] = [shell / 2 + w.mass * w.height**2 / 12] * 2 + [shell]
        seat = np.array([*w.machine_xy, w.plate_z]) - [0, 0, SEAT[2]]
        # the arm finds the spout where the cameras saw it, less their disagreement
        seat[:2] += np.array(SPOUT_SEEN) - w.camera_bias - SEAT[:2]
        d.mocap_pos[self.mocap["machine"]] = seat
        d.mocap_pos[self.mocap["tray"]] = self.base + [w.cup_xy[0], w.cup_xy[1], w.tray_z - 0.0155]
        d.qpos[self.cup_q : self.cup_q + 7] = [*(self.base + [*w.cup_xy, w.tray_z + 0.0002]), 1, 0, 0, 0]
        self.q = np.array(park, float)
        self.v = np.zeros(6)
        self.last = self.q.copy()
        self.queue = deque([self.q.copy()] * max(int(np.rint((self.wait.max() + w.delay_s) / STEP)), 0))
        self.jaw, self.force, self.clung = OPEN, 1.5, None
        self.heard = self.q.copy(), OPEN + w.jaw_bias  # the last joint and gripper reading that came through
        d.qpos[self.arm] = d.ctrl[self.arm] = self._true(self.q)
        d.qpos[self.fingers] = d.ctrl[self.fingers] = OPEN / 2
        m.eq_data[self.pair][0] = 0
        self.bumps = {}
        mj.mj_forward(m, d)
        return self

    def spout(self):
        """Where the arm really has to put the cup's axis."""
        return np.array(SPOUT_SEEN) - self.world.camera_bias + self.world.machine_xy

    def _true(self, q):
        """Joints as they are when the encoder says ``q``: the shoulder hangs."""
        if not self.world.droop:
            return q
        return q + np.array([0, self.world.droop / 0.5, 0, 0, 0, 0])

    def _during(self, spans):
        return next((s for s in spans if s and s[0] <= self.t < s[0] + s[1]), None)

    # ---- time ----------------------------------------------------------------------------------------------------
    def send(self, target):
        """A joint target on its way to the arm. While the bus stalls it is lost."""
        if not self._during(self.world.stalls):
            self.last = np.array(target, float)

    def advance(self, seconds):
        """Let time pass in steps of STEP; a remainder is kept for the next call."""
        m, d = self.m, self.d
        n = round(STEP / m.opt.timestep)
        lead = LEAD - (n - 1) * m.opt.timestep / 2
        self.owed += seconds
        while self.owed > STEP - 1e-9:
            self.owed -= STEP
            self.queue.append(np.clip(self.last, self.lower, self.upper))
            goal = self.queue.popleft()
            self.v = _speed(goal - self.q, self.v, *self.pace, STEP, self.top * self.percent)
            self.q = self.q + self.v * STEP
            d.ctrl[self.arm] = self._true(self.q) + lead * self.v
            self._drive_jaw()
            mj.mj_step(m, d, n)
            self.t += STEP
            if not self._during(self.world.stalls):
                self.heard = self.q.copy(), float(d.qpos[self.fingers].sum()) + self.world.jaw_bias
            self._feel()

    def tick(self, target=None):
        """Send one joint target (None: keep the last) and let TICK seconds pass."""
        if target is not None:
            self.send(target)
        self.advance(TICK)

    def _drive_jaw(self):
        m, d, w = self.m, self.d, self.world
        weak = self._during([w.cutoff])
        push = max(self.force * w.jaw_force * (weak[2] if weak else 1.0), 0.05)
        m.actuator_forcerange[self.fingers] = [-push, push]
        goal = np.full(2, (self.jaw - w.jaw_bias) / 2)
        lead = w.jaw_lead  # the gap's middle is off by half of this; the reading, one motor's, does not show it
        if self.clung is not None:  # one pad still sticks to the paper while the other already leaves
            if self.t < self.clung[0]:
                lead = d.qpos[self.fingers[1]] - d.qpos[self.fingers[0]]
                goal[:] = 2 * goal[0] - self.clung[1], self.clung[1]
            else:
                self.clung = None
        m.eq_data[self.pair][0] = lead
        d.ctrl[self.fingers] = goal if self.clung is not None else goal + [-lead / 2, lead / 2]

    def _feel(self):
        """Peak contact force (N) between kinds of things, for the score. A cup that flies off is the solver's doing."""
        m, d, f = self.m, self.d, np.zeros(6)
        if not np.linalg.norm(d.qvel[self.cup_v : self.cup_v + 3]) < 4:  # m/s; a fall to the floor reaches 4
            raise Diverged(f"cup at {np.linalg.norm(d.qvel[self.cup_v:self.cup_v + 3]):.0f} m/s")
        for i in range(d.ncon):
            a, b = sorted(self.owner[g] for g in d.contact.geom[i])
            if (a, b) in (("arm", "cup"), ("cup", "tray"), ("cup", "plate")):
                continue
            mj.mj_contactForce(m, d, i, f)
            if f[0] > self.bumps.get((a, b), 0.05):
                self.bumps[a, b] = float(f[0])

    # ---- what the program can do and see -------------------------------------------------------------------------
    def grip(self, width, force):
        if self._during(self.world.stalls):  # the gripper hangs on the same bus
            return
        if width > self.jaw + 0.005 and self.world.stick_s and self.clung is None and self.width() < 0.08:
            self.clung = (self.t + self.world.stick_s, float(self.d.qpos[self.fingers[1]]))
        self.jaw, self.force = float(width), float(force)

    def joints(self):
        """The encoder; while the bus stalls, what it said last."""
        return self.heard[0].copy()

    def width(self):
        return self.heard[1]

    def look(self):
        """The cup's axis as the top cameras report it, or None: missed, tipped over, or the hand is in the way."""
        at, tilt = self.truth()
        w = self.world
        hidden = np.linalg.norm(self.tool()[:2] - at[:2]) < 0.10  # the real cameras see a cup 12 cm from the parked hand
        if hidden or tilt > 20 or self.rng.random() < w.camera_miss:
            return None
        s = np.clip(np.linalg.norm(at[:2] - w.cup_xy) / 0.35, 0, 1)  # 0 at the tray, 1 at the spout, even in between
        return at[:2] + (1 - s) * np.array(w.tray_bias) + s * np.array(w.camera_bias) + self.rng.normal(0, w.camera_noise, 2)

    def tool(self):
        r = self.d.xmat[self.hand].reshape(3, 3)
        return self.d.xpos[self.hand] + TOOL * r[:, 2] - self.base

    # ---- for the score only --------------------------------------------------------------------------------------
    def truth(self):
        """Middle of the cup's foot, and its tilt in degrees."""
        q = self.d.qpos[self.cup_q : self.cup_q + 7]
        up = self.d.xmat[self.cup_body].reshape(3, 3)[2, 2]
        return q[:3] - self.base, float(np.degrees(np.arccos(np.clip(up, -1, 1))))
