"""TwinRSI · assemble a workcell, fit from images and validate offline."""

import argparse
import json
from pathlib import Path
import sys


def main():
    extensions = {
        "run": "verify a complete scene and policy experiment",
        "station": "package the physical overlay for Isaac",
        "asset": "segmented point cloud to hollow vessel USD",
        "contact": "estimate mass, sliding friction and rebound",
        "lab": "Isaac Sim rigid body replay and identification benchmark",
        "archive": "prepare existing PiPER logs and CAD",
        "cloud": "align VGGT depth with camera baseline and SAM 2 regions",
        "contour": "register CAD silhouettes",
        "dynamics": "identify offline response from traces",
        "agent": "generate and compare bounded policy edits",
        "physics": "prepare or run paired Isaac articulation trials",
        "decision": "verify paired PhysX results and select a policy",
        "vision": "SAM 2 / VGGT GPU inference",
    }
    if len(sys.argv) > 1 and sys.argv[1] in extensions:
        import runpy

        command = sys.argv.pop(1)
        sys.argv[0] += " " + command
        runpy.run_module(
            "twinrsi." + ("workflow" if command == "run" else command), run_name="__main__"
        )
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
