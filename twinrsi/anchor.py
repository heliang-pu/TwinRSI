"""Use registered camera rays and a known support plane to constrain an upright cylinder."""

import numpy as np
from pathlib import Path
from .common import require, load, sha, verify, dump


def solve(initial, views, plane, wall=None):
    theta = np.arange(128) * np.pi / 64
    angles = np.arange(32) * np.pi / 16
    directions = np.stack([np.cos(angles), np.sin(angles)])
    targets = []
    for K, T, mask in views:
        padded = np.pad(mask.astype(int), 1)
        h, w = mask.shape
        count = sum(padded[j : j + h, i : i + w] for i in range(3) for j in range(3))
        mask = mask & (count >= 3)
        y, x = np.nonzero(mask)
        require(len(y) > 100, "not enough vessel pixels")
        targets.append(np.max(np.column_stack([x, y]) @ directions, axis=0))

    def errors(params):
        x, y, r, h = params
        ring = np.column_stack(
            [x + r * np.cos(theta), y + r * np.sin(theta), np.full(len(theta), plane)]
        )
        pts = np.vstack([ring, ring + [0, 0, h]])
        deviations = []
        for (K, T, _), goal in zip(views, targets):
            q = (pts - T[:3, 3]) @ T[:3, :3]
            require(np.all(q[:, 2] > 0.01), "behind camera")
            pix = q @ K.T
            uv = pix[:, :2] / pix[:, 2:]
            deviations.append((uv @ directions).max(0) - goal)
        return np.stack(deviations)

    p = np.array(initial, float)
    trace = []

    # Alternating directions are withheld from the fit.
    def residual(v):
        res = errors(v)[:, ::2].ravel()
        if wall is not None:
            n, d = wall
            violation = (
                v[:2] @ n[:2]
                + np.linalg.norm(n[:2]) * v[2]
                + n[2] * (plane + v[3] + 0.0008)
                - d
                + 0.001
            )
            res = np.r_[res, max(0.0, violation) * 1e5]
        return res

    for _ in range(30):
        y = residual(p)
        j = np.column_stack([(residual(p + d) - y) / 0.00001 for d in np.eye(4) * 0.00001])
        require(np.linalg.matrix_rank(j) == 4 and np.linalg.cond(j) < 1e4, "ill-conditioned anchor")
        w = np.minimum(1.0, 4 / np.maximum(np.abs(y), 0.001))
        if wall is not None:
            w[-1] = 1.0
        step = np.linalg.lstsq(j * w[:, None], -y * w, rcond=None)[0]
        trace.append(p.tolist())
        if np.linalg.norm(step) < 1e-7:
            break
        p += np.clip(step, -0.035, 0.035)
        require(min(p[2:]) > 0.003, "degenerate vessel")

    def stats(v):
        e = np.abs(errors(v)[:, 1::2])
        return dict(
            median_px=float(np.median(e)),
            p95_px=float(np.percentile(e, 95)),
            per_view_median_px=np.median(e, axis=1).tolist(),
        )

    return p, dict(trace=trace, baseline_at_plane=stats(initial), candidate=stats(p))


def refine(project, masks, config, cloud):
    from pxr import Usd, UsdGeom

    cfg = load(project / "project.json")
    job = load(project / "bundle/job.json")
    src = load(masks / "vision.json")
    verify(project / "bundle", job["files"])
    require(sha(project / "project.json") == job["config_sha256"], "project changed")
    st = Usd.Stage.Open(str(project / "bundle/scene.usda"))
    cache = UsdGeom.XformCache(0)
    anchor = st.GetPrimAtPath(config["anchor"]["support_frame"])
    require(anchor, "support frame missing")
    seat = np.asarray(cache.GetLocalToWorldTransform(anchor).ExtractTranslation())
    views = []
    for fname, ids in config["vessel"].items():
        spec = cfg["views"][Path(fname).stem]
        require(src["inputs"][fname] == sha(project / spec["fit"]), "wrong image")
        e = src["views"][fname]
        verify(masks, {e["file"]: e["sha256"]})
        mask = np.load(masks / e["file"], allow_pickle=False)["masks"][ids].any(axis=0)
        w, h = spec["size"]
        require(mask.shape == (h, w), "mask resolution")
        cam = UsdGeom.Camera.Get(st, spec["path"])
        c = cam.GetCamera(0)
        T = np.asarray(cache.GetLocalToWorldTransform(cam.GetPrim())).T @ np.diag([1, -1, -1, 1])
        K = np.array(
            [
                [
                    w * c.focalLength / c.horizontalAperture,
                    0,
                    w * (0.5 - c.horizontalApertureOffset / c.horizontalAperture),
                ],
                [
                    0,
                    h * c.focalLength / c.verticalAperture,
                    h * (0.5 + c.verticalApertureOffset / c.verticalAperture),
                ],
                [0, 0, 1.0],
            ]
        )
        views.append((K, T, mask))
    wall = None
    if config["anchor"].get("guard"):
        # Front plane of the measured trapezoidal guard in its own yaw frame.
        prim = st.GetPrimAtPath(config["anchor"]["guard"])
        m = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        q = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        low, high = q[:, 2].min(), q[:, 2].max()
        front = q[np.isclose(q[:, 2], low), 0].min()
        top = q[np.isclose(q[:, 2], high), 0].min()
        n = np.array([1.0, 0.0, (front - top) / (high - low)])
        n = m[:3, :3] @ n
        n /= np.linalg.norm(n)
        require(
            n[2] >= 0 and n[2] < 0.99 and np.isclose(m[2, 2], 1.0), "unsupported guard orientation"
        )
        v = q @ m[:3, :3].T + m[:3, 3]
        d = float((v @ n).min())
        require(seat @ n < d, "seat behind guard")
        wall = n, d
    p, review = solve([*cloud["xy_m"], cloud["radius_m"], cloud["height_m"]], views, seat[2], wall)
    if wall is not None:
        margin = float(
            d - n[:2] @ p[:2] - n[2] * (seat[2] + p[3] + 0.0008) - np.linalg.norm(n[:2]) * p[2]
        )
        require(margin > 0.0006, "candidate would intersect rear wall")
        review["initial_clearance_mm"] = margin * 1000
    require(
        review["candidate"]["p95_px"] <= config["anchor"]["max_p95_px"],
        "anchored mask residual too large: " + str(review["candidate"]),
    )
    require(
        np.linalg.norm(p[:2] - seat[:2]) + p[2] < min(cloud["support_size_m"]) / 2,
        "vessel off support",
    )
    review.update(
        raw_geometry=cloud,
        station_sha256=sha(project / "bundle/job.json"),
        masks_sha256=sha(masks / "vision.json"),
        seat_offset_mm=float(1000 * np.linalg.norm(p[:2] - seat[:2])),
    )
    return (
        dict(
            cloud,
            xy_m=p[:2].tolist(),
            radius_m=p[2],
            height_m=p[3],
            support_z_m=float(seat[2]),
            support_xy_m=seat[:2].tolist(),
        ),
        review,
    )


def compose(project, out, config):
    import os
    from pxr import Usd, UsdGeom, UsdPhysics

    options = config["anchor"]
    f = out / "station.usda"
    stage = Usd.Stage.CreateNew(str(f))
    stage.GetRootLayer().subLayerPaths = [
        "./asset.usda",
        os.path.relpath(project / "bundle/scene.usda", out),
    ]
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    # Use the station's own physical tray. Do not stack duplicate collision shapes.
    tray = stage.GetPrimAtPath(options["tray"])
    old = stage.GetPrimAtPath(options["replace"])
    require(
        tray
        and tray.HasAPI(UsdPhysics.CollisionAPI)
        and old
        and options["replace"].startswith("/World/Observed/"),
        "invalid station overlay",
    )
    require(UsdPhysics.CollisionAPI(tray).GetCollisionEnabledAttr().Get(), "disabled tray")
    if options.get("reuse_visuals"):
        from pxr import Sdf

        vessel = stage.GetPrimAtPath("/World/Vessel")
        for p in vessel.GetChildren():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdGeom.Imageable(p).MakeInvisible()
        visual = UsdGeom.Xform.Define(stage, "/World/Vessel/Visual")
        lo = []
        hi = []
        for p in old.GetChildren():
            if not p.IsA(UsdGeom.Mesh) or p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
            lo.append(pts.min(0))
            hi.append(pts.max(0))
            spec = p.GetPrimStack()[-1]
            Sdf.CopySpec(
                spec.layer,
                spec.path,
                stage.GetRootLayer(),
                visual.GetPath().AppendChild(p.GetName()),
            )
        require(lo, "missing vessel visual")
        low, high = np.min(lo, axis=0), np.max(hi, axis=0)
        require(
            abs(low[2]) < 1e-5 and np.linalg.norm((low + high)[:2]) < 0.001,
            "expected centered vessel mesh",
        )
        cylinder = UsdGeom.Cylinder.Get(stage, "/World/Vessel/Bottom")
        radius = cylinder.GetRadiusAttr().Get()
        wall = stage.GetPrimAtPath("/World/Vessel/Wall0")
        if wall.IsA(UsdGeom.Mesh):
            pts = np.asarray(UsdGeom.Mesh(wall).GetPointsAttr().Get())
            radius = float(np.linalg.norm(pts[:, :2], axis=1).max())
            h = float(pts[:, 2].max())
        else:
            h = wall.GetAttribute("xformOp:scale").Get()[2] + cylinder.GetHeightAttr().Get()
        visual.AddScaleOp().Set(
            (
                2 * radius / float(high[0] - low[0]),
                2 * radius / float(high[1] - low[1]),
                h / float(high[2]),
            )
        )
    old.SetActive(False)
    stage.GetPrimAtPath("/World/Support").SetActive(False)
    stage.GetRootLayer().Save()


def preserve(project, cfg, geom, review):
    from pxr import Usd, UsdGeom as G, UsdPhysics

    st = Usd.Stage.Open(str(project / "bundle/scene.usda"))
    prim = st.GetPrimAtPath(cfg["anchor"]["replace"])
    cache = G.XformCache(0)
    m = np.asarray(cache.GetLocalToWorldTransform(prim))
    require(np.allclose(m[:3, :3], np.eye(3), atol=1e-5), "expected upright unscaled CAD")
    vertices = np.vstack(
        [
            np.asarray(G.Mesh(c).GetPointsAttr().Get())
            for c in prim.GetChildren()
            if c.IsA(G.Mesh) and not c.HasAPI(UsdPhysics.CollisionAPI)
        ]
    )
    require(abs(m[3, 2] - geom["support_z_m"]) < 0.001, "CAD not seated on support")
    radii = np.linalg.norm(vertices[:, :2], axis=1)
    foot = float(radii[vertices[:, 2] < 0.001].max())
    radius = float(radii.max())
    h = float(vertices[:, 2].max())
    gap = np.linalg.norm(m[3, :2] - geom["xy_m"])
    require(
        0 < foot <= radius
        and gap < cfg["anchor"]["max_cad_offset_mm"] * 0.001
        and 0.7 < geom["height_m"] / h < 1.3
        and 0.7 < geom["radius_m"] / radius < 1.3,
        "CAD disagrees with scene",
    )
    review.update(
        cad_offset_mm=float(gap * 1000),
        fitted_geometry=geom,
        selection="existing CAD constrained by observations",
    )
    review["fit_clearance_mm"] = review.pop("initial_clearance_mm")
    return dict(
        geom, xy_m=m[3, :2].tolist(), foot_m=foot, radius_m=radius, height_m=h, spawn_gap_m=0.0
    )
