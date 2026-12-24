"""Run the station's own cup program (tablet_tap, scripts/coffee_exec.py) on the twin instead of the arm.

The program is imported from where it lives, neither copied nor changed. Two things are put in its place for the time of a
run: the arm object, and the clock, so that its waits let the twin's time pass. Nothing here can reach a motor: the function
that would open the real arm is disabled first.
"""

import contextlib
import importlib
import io
import sys
from types import SimpleNamespace
from unittest import mock
import numpy as np
from .recorder import recording

STEP_LIMIT = 0.04  # rad between two targets, PiperPenArm's max_joint_step_rad


class Clock:
    """Stands in for the ``time`` module."""

    def __init__(self, bench):
        self.bench = bench

    def sleep(self, seconds):
        self.bench.advance(max(seconds, 0))

    def monotonic(self):
        return self.bench.t + self.bench.owed

    time = perf_counter = monotonic


class Arm:
    """What the program uses of its arm object, answered by the twin."""

    def __init__(self, bench):
        self.bench, self.gripper_width_m = bench, bench.width()
        self._arm = SimpleNamespace(
            _gripper=SimpleNamespace(move_gripper_m=lambda value, force: bench.grip(value, force)),
            _robot=SimpleNamespace(set_speed_percent=lambda percent: setattr(bench, "percent", percent)),
        )

    def read(self):
        self.gripper_width_m = self.bench.width()
        return self.bench.joints()

    def command(self, q):
        step = float(np.abs(np.asarray(q) - self.bench.last).max())
        if step > STEP_LIMIT + 1e-9:  # the real arm object refuses such a target too
            raise RuntimeError(f"target jumps {step:.3f} rad")
        self.bench.send(q)


class Log(io.TextIOBase):
    """Collects printed lines with the twin's time."""

    def __init__(self, bench):
        self.bench, self.lines, self.part = bench, [], ""

    def write(self, text):
        self.part += text
        while "\n" in self.part:
            line, self.part = self.part.split("\n", 1)
            self.lines.append((round(self.bench.t, 2), line))
        return len(text)


def _refuse(*_, **__):
    raise RuntimeError("the twin never opens the real arm")


class Program:
    """The live program found under ``root``."""

    def __init__(self, root):
        for p in (root / "scripts", root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        self.exec = importlib.import_module("coffee_exec")
        self.modules = [self.exec, *(importlib.import_module("tablet_tap.robot." + n) for n in ("executor", "piper"))]
        self.exec.open_arm = _refuse
        self.segment = importlib.import_module("tablet_tap.core.motion").Segment
        side = importlib.import_module("calibrate_wrists_bench").side_setup
        self.setup = side(importlib.import_module("tablet_tap.config").SetupStore().load(), "left")
        self.park = np.asarray(self.setup.park_q, float)

    def run(self, bench, saved, *, force=1.5, extra_mm=4.0, record=None):
        """Carry out a plan the live planner saved. Returns what the program printed, with times. ``record``: a file for
        recorder.py's log of the run."""
        plan = [("joint", (np.array(saved["rows"][0]["q"][1]), "to the cup"))]
        for row in saved["rows"][1:-1]:
            seg = row["kind"] == "seg"
            plan.append((row["kind"], self.segment(row["name"], np.array(row["q"]), settle=True) if seg else None))
        clock, said = Clock(bench), Log(bench)
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(said):
            for module in self.modules:
                stack.enter_context(mock.patch.object(module, "time", clock))
            arm = Arm(bench)
            if record:
                arm = stack.enter_context(recording(arm, record, clock.monotonic))
            try:
                self.exec.execute(
                    arm, plan, self.park, self.setup, coffee=saved["to"] == "B", force=force, extra_mm=extra_mm,
                    stop={"now": False}, close_from_m=saved.get("close_from_m", 0.074),
                )  # fmt: skip
            except SystemExit as stopped:
                print("stopped:", stopped)
        return said.lines

