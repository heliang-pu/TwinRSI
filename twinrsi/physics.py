"""Paired Isaac Sim 5.1 articulation audit. No real controller interfaces."""

import argparse
from pathlib import Path
import sys
import numpy as np
from .common import sha, verify, load, dump, require


def prepare(root, agent, out):
    from .agent import compile_policy, source
    from .dynamics import dataset

    cfg, splits = dataset(root)
    experiment = load(agent / "proposal.json")
    require(
        experiment["manifest_sha256"] == sha(root / "manifest.json")
        and cfg["settings"] == dict(hz=10, interp_hz=50, speed_percent=50),
        "unexpected input",
    )
    require(
        cfg["channels"] == [s + "_j" + str(i) for s in ("left", "right") for i in range(1, 7)],
        "channel order",
    )
    program = experiment["edits"]
    policy = compile_policy(program)
    require(
        source(program) == (agent / "candidate.py").read_text()
        and sha(agent / "candidate.py") == experiment["candidate_sha256"],
        "candidate changed",
    )
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, _, ref, _ in splits["test"]:
        np.savez(out / name, baseline=ref, candidate=policy(ref))
        files[name] = sha(out / name)
    dump(
        out / "audit.json",
        dict(files=files, candidate_sha256=experiment["candidate_sha256"], simulation_only=True),
    )


def measure(a):
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import open_stage
    from pxr import UsdPhysics, PhysxSchema, UsdGeom, Usd, Gf
    import omni.usd
    from .dynamics import stats

    job = load(a.bundle / "job.json")
    verify(a.bundle, job["files"])
    inputs = load(a.inputs / "audit.json")
    verify(a.inputs, inputs["files"])
    require(open_stage(str((a.bundle / "scene.usda").resolve())), "open stage failed")
    st = omni.usd.get_context().get_stage()
    st.SetEditTarget(st.GetSessionLayer())
    # Preserve the original USD. PhysX needs decomposed translation and orientation ops.
    cache = UsdGeom.XformCache(0)
    poses = [
        (p, cache.GetLocalTransformation(p)[0])
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/robot"))
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    for p, m in poses:
        xf = UsdGeom.Xformable(p)
        require(abs(np.linalg.det(np.array(m)[:3, :3]) - 1) < 1e-5, "scaled body")
        xf.ClearXformOpOrder()
        o = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, "sim")
        t = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "sim")
        xf.SetXformOpOrder([t, o])
        t.Set(m.ExtractTranslation())
        o.Set(Gf.Quatf(m.ExtractRotationQuat()))
    path = "/World/robot/root_joint"
    art = PhysxSchema.PhysxArticulationAPI.Apply(st.GetPrimAtPath(path))
    art.CreateSolverPositionIterationCountAttr().Set(12)
    art.CreateSolverVelocityIterationCountAttr().Set(4)
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1 / 250,
        rendering_dt=1 / 50,
        backend="numpy",
        device="cpu",
        physics_prim_path="/physicsScene",
    )
    world.get_physics_context().enable_gpu_dynamics(False)
    world.get_physics_context().set_solver_type("TGS")
    robot = Articulation(prim_paths_expr=path, name="bench")
    world.scene.add(robot)
    expected = [f"{s}_joint{i}" for s in ("left", "right") for i in range(1, 7)]
    summary = {}
    errors = {"baseline": [], "candidate": []}
    for name in inputs["files"]:
        track = np.load(a.inputs / name, allow_pickle=False)
        ref = track["baseline"]
        require(
            ref.shape == track["candidate"].shape and np.array_equal(ref[0], track["candidate"][0]),
            "mismatched trial",
        )
        summary[name] = {}
        for label in errors:
            world.reset()
            dofs = list(robot.dof_names)
            indices = [dofs.index(j) for j in expected]
            require(
                len(dofs) == 16 and abs(world.get_physics_dt() - 0.004) < 1e-7,
                "invalid articulation",
            )
            arm = np.isin(dofs, expected)
            robot.set_gains(
                kps=np.where(arm, 70000.0, 300.0).astype("f")[None],
                kds=np.where(arm, 1000.0, 30.0).astype("f")[None],
            )
            robot.set_max_efforts(np.where(arm, 100.0, 10.0).astype("f")[None])
            target = np.full((1, len(dofs)), 0.015, dtype="f")
            target[0, indices] = ref[0]
            robot.set_joint_positions(target.copy())
            robot.set_joint_velocities(np.zeros_like(target))
            robot.set_joint_velocity_targets(np.zeros_like(target))
            robot.set_joint_position_targets(target)
            for _ in range(50):
                world.step(render=False)
            actual = [robot.get_joint_positions()[0, indices].copy()]
            u = track[label]
            for j in range(1, len(u)):
                for i in range(1, 6):
                    target[0, indices] = u[j - 1] + (u[j] - u[j - 1]) * (i / 5)
                    robot.set_joint_position_targets(target)
                    for _ in range(5):
                        world.step(render=False)
                actual.append(robot.get_joint_positions()[0, indices].copy())
            actual = np.asarray(actual)
            require(np.isfinite(actual).all(), "nonfinite PhysX result")
            err = np.rad2deg(actual - ref)
            errors[label].append(err)
            summary[name][label] = stats(err)
            np.savez_compressed(
                a.out / (label + "_" + name), actual=actual, reference=ref, command=u
            )
            print("TRIAL", name, label, stats(err), flush=True)
    aggregate = {k: stats(np.vstack(e)) for k, e in errors.items()}
    passed = all(
        m["candidate"]["p95_deg"] < m["baseline"]["p95_deg"]
        and m["candidate"]["max_deg"] <= m["baseline"]["max_deg"]
        for m in [aggregate, *summary.values()]
    )
    result = dict(
        aggregate=aggregate,
        episodes=summary,
        passed=passed,
        solver="Isaac Sim 5.1 PhysX TGS",
        inputs_sha256=sha(a.inputs / "audit.json"),
        job_sha256=sha(a.bundle / "job.json"),
        candidate_sha256=inputs["candidate_sha256"],
        simulation_only=True,
        physical_authorization=False,
    )
    dump(a.out / "result.json", result)
    print("TWINRSI_PHYSICS_DONE", aggregate, passed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    for name in ["bundle", "inputs", "out"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.bundle, a.inputs, a.out)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(dict(headless=True, multi_gpu=False, limit_cpu_threads=6))
    try:
        measure(a)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
