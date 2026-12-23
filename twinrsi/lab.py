"""Isaac Sim contact experiments. Reference parameters stay outside the observation log."""

import sys
from pathlib import Path
import numpy as np
from .common import require, dump, load, sha


def experiment(root, out, station=False):
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.utils.stage import open_stage
    from pxr import UsdPhysics as Ph, PhysxSchema as Px, UsdGeom as G, UsdShade, Usd, Gf
    import omni.usd

    meta = load(root / "asset.json")
    scene = root / ("station.usda" if station else "asset.usda")
    require(
        meta["station_overlay_sha256" if station else "usd_sha256"] == sha(scene)
        and sha(root / "asset.usda") == meta["usd_sha256"]
        and open_stage(str(scene.resolve())),
        "bad vessel USD",
    )
    st = omni.usd.get_context().get_stage()
    st.SetEditTarget(st.GetSessionLayer())
    if station:
        # Isolate the appliance and its original support mesh from unrelated articulations.
        for child in list(st.GetPrimAtPath("/World").GetChildren()):
            if child.GetName() not in ("Vessel", "Coffee", "Material"):
                child.SetActive(False)
    g = meta["geometry"]
    x, y = g["xy_m"]
    z = g["support_z_m"]
    expected = dict(mass_kg=0.135, mu_dynamic=0.32, mu_static=0.48, restitution=0.55)
    hz = 500
    mat = UsdShade.Material.Define(st, "/World/LabMaterial")
    api = Ph.MaterialAPI.Apply(mat.GetPrim())
    api.CreateDynamicFrictionAttr(expected["mu_dynamic"])
    api.CreateStaticFrictionAttr(expected["mu_static"])
    api.CreateRestitutionAttr(expected["restitution"])

    def add(path, pos, size, dynamic=True, sphere=False, mass=0.135):
        if sphere:
            obj = G.Sphere.Define(st, path)
            obj.CreateRadiusAttr(size)
        else:
            obj = G.Cube.Define(st, path)
            obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if not sphere:
            obj.AddScaleOp().Set(Gf.Vec3f(*size))
        prim = obj.GetPrim()
        Ph.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
        if dynamic:
            Ph.RigidBodyAPI.Apply(prim)
            Ph.MassAPI.Apply(prim).CreateMassAttr(mass)
            a = Px.PhysxRigidBodyAPI.Apply(prim)
            a.CreateLinearDampingAttr().Set(0.0)
            a.CreateSleepThresholdAttr().Set(0.0)
            a.CreateSolverPositionIterationCountAttr().Set(12)
            a.CreateSolverVelocityIterationCountAttr().Set(4)

    add("/World/Probe", (x, y, z + g["height_m"] + 0.04), 0.007, sphere=True, mass=0.002)
    add("/World/Surface", (0.0, 0.0, -0.025), (4.0, 4.0, 0.05), False)
    trials = []
    for i, f in enumerate([0.0, 0.13, 0.26, 0.39, 0.19, 0.32]):
        add(f"/World/Slide{i}", (-1.3, -1.5 + i * 0.24, 0.0101), (0.1, 0.1, 0.02))
        trials.append(
            dict(id=f"slide{i}", kind="slide", split="fit" if i < 4 else "check", force_n=f)
        )
    for i, h in enumerate([0.17, 0.26, 0.34, 0.21, 0.30]):
        add(f"/World/Drop{i}", (0.2, -1.5 + i * 0.28, h + 0.025), 0.025, sphere=True)
        trials.append(dict(id=f"drop{i}", kind="bounce", split="fit" if i < 3 else "check"))
    for i, rate in enumerate([2.0, 2.4, 2.2]):
        add(f"/World/Ramp{i}", (-0.65, 0.5 + i * 0.26, 0.0101), (0.1, 0.1, 0.02))
        trials.append(
            dict(id=f"ramp{i}", kind="ramp", split="fit" if i < 2 else "check", rate_n_s=rate)
        )
    for p in st.Traverse():
        if p.HasAPI(Ph.CollisionAPI):
            c = Px.PhysxCollisionAPI.Apply(p)
            c.CreateContactOffsetAttr().Set(0.00045)
            c.CreateRestOffsetAttr().Set(0.0)
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1 / hz,
        rendering_dt=1 / 50,
        backend="numpy",
        device="cpu",
    )
    world.get_physics_context().enable_gpu_dynamics(False)
    world.get_physics_context().set_solver_type("TGS")
    bodies = {}
    for kind in ["Slide", "Drop", "Ramp", "Vessel", "Probe"]:
        path = "/World/" + kind + (".*" if kind in ["Slide", "Drop", "Ramp"] else "")
        bodies[kind] = RigidPrim(prim_paths_expr=path, name=kind, reset_xform_properties=False)
        world.scene.add(bodies[kind])
    world.reset()
    require(abs(world.get_physics_dt() - 1 / hz) < 1e-7, "physics Hz")
    for k in ("Slide", "Drop", "Ramp"):
        require(
            list(bodies[k].prim_paths) == [f"/World/{k}{i}" for i in range(bodies[k].count)],
            "body order changed",
        )
    result = {r["id"]: [] for r in trials}
    cup = []
    probe = []
    for i in range(340):
        if i == 25:
            bodies["Slide"].set_linear_velocities(
                np.tile(np.array([1.35, 0, 0], np.float32), (6, 1))
            )
        if i >= 25:
            for k, forces in [
                ("Slide", [r["force_n"] for r in trials if r["kind"] == "slide"]),
                ("Ramp", [r["rate_n_s"] * (i - 25) / hz for r in trials if r["kind"] == "ramp"]),
            ]:
                vec = np.zeros((len(forces), 3), np.float32)
                vec[:, 0] = forces
                bodies[k].apply_forces(vec, is_global=True)
        world.step(render=False)
        for k, j in [("Slide", 0), ("Ramp", 0), ("Drop", 2)]:
            for n, v in enumerate(bodies[k].get_linear_velocities()[:, j]):
                result[k.lower() + str(n)].append(float(v))
        cup.append(bodies["Vessel"].get_world_poses()[0][0].copy())
        probe.append(bodies["Probe"].get_world_poses()[0][0].copy())
    t = np.arange(340) / hz
    for row in trials:
        sl = (
            slice(40, 170)
            if row["kind"] == "slide"
            else slice(25, None) if row["kind"] == "ramp" else slice(None)
        )
        row["t_s"] = (t[sl] - t[sl][0]).tolist()
        row["v_m_s"] = result[row["id"]][sl]
    dump(out / "measurements.json", dict(origin="isaac_physx", gravity=9.81, trials=trials))
    dump(out / "reference.json", expected)
    cup, probe = np.asarray(cup), np.asarray(probe)
    np.savez_compressed(out / "motion.npz", t=t, cup=cup, probe=probe)
    height = float(probe[-1, 2] - cup[-1, 2])
    gap = float(cup[-1, 2] - z)
    residual = height - 0.007 - meta["assumptions"]["base_mm"] * 0.001
    offset = float(np.linalg.norm(probe[-1, :2] - cup[-1, :2]))
    drift = float(np.linalg.norm(cup[-1, :2] - [x, y]))
    passed = (
        abs(gap) < 0.001
        and abs(residual) < 0.0015
        and offset + 0.007 < g["radius_m"]
        and drift < 0.004
        and np.ptp(probe[-25:, 2]) < 0.0005
    )
    checks = dict(
        asset_sha256=sha(root / "asset.usda"),
        metadata_sha256=sha(root / "asset.json"),
        station=station,
        accepted=bool(passed),
        simulation_only=True,
        physical_authorization=False,
        usd_sha256=sha(scene),
        hz=hz,
        steps=len(t),
        support_gap_mm=gap * 1000,
        probe_height_mm=height * 1000,
        bottom_error_mm=residual * 1000,
        probe_offset_mm=offset * 1000,
        cup_drift_mm=drift * 1000,
    )
    dump(out / "stability.json", checks)
    print("TWINRSI_LAB_DONE", checks, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--station", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(dict(headless=True, multi_gpu=False, limit_cpu_threads=6))
    try:
        experiment(a.asset, a.out, a.station)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
