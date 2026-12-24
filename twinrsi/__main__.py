"""TwinRSI · assemble a workcell, fit from images and validate offline."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    modules = {"run": "workflow", "calibrate": "measured"}  # commands not named after their module
    pooled = ("trials", "improve", "loop")  # they start worker processes, which must be able to import them
    extensions = {
        "run": "verify a complete scene and policy experiment",
        "loop": "calibrate the twin, improve a program in it, sit the exam: one folder",
        "calibrate": "put everything measured about the station into one file, with spreads",
        "landing": "the live program on the real station and in the twin: where does the cup end up",
        "trials": "many goes of a program on worlds drawn from the measured station",
        "improve": "propose, try on the same worlds, keep or drop; one sealed exam",
        "recorder": "check a recorded real run against the calibrated arm",
        "station": "package the physical overlay for Isaac",
        "asset": "segmented point cloud to hollow vessel USD",
        "contact": "estimate mass, sliding friction and rebound",
        "lab": "Isaac Sim rigid body replay and identification benchmark",
        "archive": "prepare existing PiPER logs and CAD",
        "cloud": "align VGGT depth with camera baseline and SAM 2 regions",
        "contour": "register CAD silhouettes",
        "dynamics": "identify offline response from traces",
        "servo": "identify the arm's joint planner from traces",
        "rollouts": "import real recordings, seal a batch, grade predictions once",
        "agent": "generate and compare bounded policy edits",
        "physics": "paired arm replay in Isaac or MuJoCo",
        "decision": "verify paired PhysX results and select a policy",
        "vision": "SAM 2 / VGGT GPU inference",
    }
    if len(sys.argv) > 1 and sys.argv[1] in extensions:
        import importlib
        import runpy

        command = sys.argv.pop(1)
        if command in (*pooled, "calibrate", "landing", "recorder"):
            # thousands of tiny matrices, and worker processes beside each other: threads would only get in the way
            os.environ.setdefault("OMP_NUM_THREADS", "1")
        sys.argv[0] += " " + command
        name = "twinrsi." + modules.get(command, command)
        if command in pooled:
            try:
                importlib.import_module(name).main()
            except ImportError as e:
                print("TwinRSI:", e, "- needs: uv pip install -e '.[loop]'", file=sys.stderr)
                return 2
            except (OSError, ValueError, RuntimeError) as e:
                print("TwinRSI:", e, file=sys.stderr)
                return 2
        else:
            runpy.run_module(name, run_name="__main__")
        return 0
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="command")
    for name, description in extensions.items():
        sub.add_parser(name, help=description)
    for cmd, help_text in (
        ("recheck", "measure drift in a fresh Isaac replay"),
        ("export", "package a decision for an independent Isaac replay"),
        ("init", "create a standalone CAD example"),
        ("piper", "snapshot the PiPER station"),
        ("build", "freeze the USD and render plan"),
        ("tune", "fit, validate and publish a versioned offline decision"),
        ("verify", "check input and render hashes"),
    ):
        parser = sub.add_parser(cmd, help=help_text)
        parser.add_argument("root", type=Path)
        if cmd in ("export", "recheck"):
            parser.add_argument("dest", type=Path)
            parser.add_argument("--decision", type=Path, help="default ROOT/decision")
        if cmd == "piper":
            parser.add_argument("--bench", type=Path, required=True)
            parser.add_argument("--captures", type=Path, required=True)
        if cmd == "init":
            parser.add_argument(
                "--target", action="store_true", help="build the synthetic reference scene instead"
            )
        if cmd == "tune":
            parser.add_argument(
                "--out", type=Path, help="new decision directory, default ROOT/decision"
            )
    a = p.parse_args()
    root = a.root.resolve()
    try:
        if a.command == "recheck":
            from .export import recheck

            print(json.dumps(recheck(root, a.decision or root / "decision", a.dest), indent=2))
        elif a.command == "export":
            from .export import export

            export(root, a.decision or root / "decision", a.dest)
            print(a.dest / "job.json")
        elif a.command == "init":
            from .example import init

            init(root, a.target)
            print(root / "project.json")
        elif a.command == "piper":
            from .piper import import_station

            import_station(a.bench, a.captures, root)
            print(root / "project.json")
        elif a.command == "build":
            from .build import build

            job = build(root, root / "bundle")
            print(root / "bundle/scene.usda")
            print(
                len(job["views"]) * len(job["variants"]) * len(job["exposures"]), "planned images"
            )
        elif a.command == "verify":
            from .optimize import inputs

            _, frames = inputs(root)
            print(len(frames["images"]), "render hashes verified")
        elif a.command == "tune":
            from .optimize import tune

            dest = a.out or root / "decision"
            result = tune(root, dest)
            print(
                json.dumps(
                    {k: result[k] for k in ("variant", "accepted", "mean_gain", "reasons")},
                    ensure_ascii=False,
                )
            )
            print((dest / "report.html").resolve())
    except (KeyError, TypeError, OSError, RuntimeError, ValueError) as e:
        print("TwinRSI:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
