"""Standalone Isaac 5.1 worker. Only a scene bundle and a render plan go to the GPU."""

import argparse
from pathlib import Path
import sys
from .common import dump, load, require, sha, verify


def capture(app, folder, job, out, spp):
    import numpy as np
    import cv2
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from pxr import UsdGeom
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.sensors.camera import Camera

    cv2.setNumThreads(1)
    require(open_stage(str(folder / "scene.usda")), "Unable to load scene")
    st = omni.usd.get_context().get_stage()
    st.SetEditTarget(st.GetSessionLayer())
    settings = carb.settings.get_settings()
    for k in (
        "exts/isaacsim.core.throttling/enable_async",
        "app/asyncRendering",
        "rtx/ecoMode/enabled",
    ):
        settings.set("/" + k, False)
    rep.orchestrator.set_capture_on_play(False)
    app.reset_render_settings()
    sensors = {}
    calibrated = {}
    for name, v in job["views"].items():
        obj = st.GetPrimAtPath(v["path"])
        require(obj and obj.IsA(UsdGeom.Camera), name)
        lens = [
            obj.GetAttribute(k)
            for k in (
                "focalLength",
                "horizontalAperture",
                "verticalAperture",
                "horizontalApertureOffset",
                "verticalApertureOffset",
                "clippingRange",
            )
        ]
        orig = [attr.Get() for attr in lens]
        pose = np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(obj)).copy()
        cam = Camera(prim_path=v["path"], resolution=tuple(v["size"]))
        cam.initialize()
        for attr, val in zip(lens, orig):
            attr.Set(val)
        require(
            np.allclose(
                np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(obj)),
                pose,
                rtol=0,
                atol=1e-7,
            ),
            "Sensor moved: " + name,
        )
        sensors[name] = cam
        calibrated[name] = (lens, orig, pose, obj)
    for _ in range(10):
        app.update()
    app.reset_render_settings()
    settings.set("/rtx/pathtracing/denoiser/enabled", True)
    require(
        settings.get("/rtx/rendermode") == "PathTracing"
        and settings.get("/rtx/pathtracing/spp") == spp,
        "RTX settings mismatch",
    )

    def step():
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

    for _ in range(7):
        step()
    iso = "/rtx/post/tonemap/filmIso"
    initial = float(settings.get(iso))
    require(initial > 0, "bad film ISO")
    base_iso = job.get("iso", initial)
    lights = {}
    for scales in job["variants"].values():
        for path in scales:
            attr = st.GetPrimAtPath(path).GetAttribute("inputs:intensity")
            lights[path] = (attr, attr.Get())
    results = {}
    try:
        for label, scales in job["variants"].items():
            for path, (attr, base) in lights.items():
                attr.Set(float(base * scales.get(path, 1)))
            for i, ev in enumerate(job["exposures"]):
                settings.set_float(iso, base_iso * 2**ev)
                step()
                step()
                for name, cam in sensors.items():
                    if "ev_by_view" in job and job["ev_by_view"][name] != ev:
                        continue
                    lens, orig, pose, obj = calibrated[name]
                    require(
                        all(attr.Get() == val for attr, val in zip(lens, orig)),
                        "Lens changed during rendering: " + name,
                    )
                    require(
                        np.allclose(
                            np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(obj)),
                            pose,
                            rtol=0,
                            atol=1e-7,
                        ),
                        "Camera moved during rendering: " + name,
                    )
                    img = cam.get_rgba()
                    w, h = job["views"][name]["size"]
                    require(
                        img is not None
                        and img.shape == (h, w, 4)
                        and img.dtype == np.uint8
                        and img[:, :, :3].std() > 1,
                        "Invalid image " + name,
                    )
                    key = f"{label}/{name}/{i:02d}.png"
                    dest = out / key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    require(cv2.imwrite(str(dest), cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)), key)
                    results[key] = sha(dest)
                print("RENDER", label, ev, len(results), flush=True)
    finally:
        settings.set_float(iso, initial)
    verify(folder, job["files"])
    dump(
        out / "render.json",
        dict(
            engine="Isaac Sim 5.1",
            renderer="PathTracing",
            job_sha256=sha(folder / "job.json"),
            iso=base_iso,
            spp=spp,
            images=results,
        ),
    )
    print("TWINRSI_DONE", len(results), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--spp", type=int, default=24)
    a = p.parse_args()
    root = a.bundle.resolve()
    out = a.out.resolve()
    job = load(root / "job.json")
    verify(root, job["files"])
    require(1 <= a.spp <= 256, "invalid spp")
    out.mkdir(parents=True, exist_ok=False)
    sys.argv = [
        sys.argv[0],
        "--/app/hydraEngine/waitIdle=1",
        "--/app/updateOrder/checkForHydraRenderComplete=1000",
        "--/plugins/carb.tasking.plugin/threadCount=5",
        "--/plugins/omni.tbb.globalcontrol/maxThreadCount=5",
    ]
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            renderer="PathTracing",
            samples_per_pixel_per_frame=a.spp,
            denoiser=True,
            max_bounces=6,
            max_specular_transmission_bounces=10,
            multi_gpu=False,
            width=640,
            height=480,
            limit_cpu_threads=5,
        )
    )
    try:
        capture(app, root, job, out, a.spp)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
