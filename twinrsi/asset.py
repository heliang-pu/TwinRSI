"""Fit a supported open vessel from segmented depth and author a standalone physics asset."""

from pathlib import Path
import numpy as np
from .common import require, load, sha, dump


def infer(cloud, cfg):
    meta = load(cloud / "alignment.json")
    require(meta["source_views"] == cfg["source_views"], "camera order changed")
    a = np.load(cloud / "points.npz", allow_pickle=False)
    require(
        len(a["xyz_m"]) == meta["points"] and "instance_in_view" in a.files,
        "unmatched or unsegmented cloud",
    )

    def collect(group):
        out = []
        for name, ids in cfg[group].items():
            require(
                len(ids) > 0
                and min(ids) >= 0
                and not set(cfg["support"].get(name, [])) & set(cfg["vessel"].get(name, [])),
                "invalid instance assignment",
            )
            use = (a["source_view"] == cfg["source_views"].index(name)) & np.isin(
                a["instance_in_view"], ids
            )
            pts = a["xyz_m"][use]
            require(len(pts) >= 100 and np.isfinite(pts).all(), "insufficient surface support")
            out.append(pts)
        return out

    tray = np.vstack(collect("support"))
    floor = float(np.median(tray[:, 2]))
    band = tray[np.abs(tray[:, 2] - floor) < 0.005, :2]
    require(len(band) >= 100, "missing support surface")
    lo, hi = np.quantile(band, [0.01, 0.99], axis=0)
    measurements = []
    for xyz in collect("vessel"):
        low, high = np.quantile(xyz, [0.02, 0.98], axis=0)
        sides = high[:2] - low[:2]
        require(
            min(sides) > 0.005 and max(sides) / min(sides) < 1.35, "expected vertical round vessel"
        )
        measurements.append([*(low[:2] + sides / 2), np.mean(sides) / 2, high[2] - floor])
    m = np.asarray(measurements)
    require(len(m) >= 2, "two independent object views required")
    discrepancy = float(np.max(np.linalg.norm(m[None, :, :2] - m[:, None, :2], axis=-1)) * 1000)
    require(
        discrepancy <= cfg["max_center_disagreement_mm"]
        and np.ptp(m[:, 2]) * 1000 <= cfg["max_radius_disagreement_mm"],
        "object views disagree",
    )
    x, y, r, h = np.median(m, axis=0)
    require(np.all(np.minimum([x, y] - lo, hi - [x, y]) > r) and h > 0, "object outside support")
    return dict(
        xy_m=[x, y],
        radius_m=r,
        height_m=h,
        support_z_m=floor,
        support_size_m=(hi - lo).tolist(),
        support_xy_m=((hi + lo) / 2).tolist(),
        view_fits_m=m.tolist(),
        center_disagreement_mm=discrepancy,
    )


def author(out, geom, params):
    from pxr import Usd, UsdPhysics as Ph, UsdShade, UsdGeom as G, Gf

    st = Usd.Stage.CreateNew(str(out / "asset.usda"))
    G.SetStageMetersPerUnit(st, 1.0)
    G.SetStageUpAxis(st, G.Tokens.z)
    root = G.Xform.Define(st, "/World").GetPrim()
    st.SetDefaultPrim(root)
    mat = UsdShade.Material.Define(st, "/World/Material")
    physical = Ph.MaterialAPI.Apply(mat.GetPrim())
    require(
        0 <= params["dynamic_friction"] <= params["static_friction"]
        and 0 <= params["restitution"] <= 1
        and params["mass_kg"] > 0,
        "invalid material",
    )
    physical.CreateDynamicFrictionAttr(params["dynamic_friction"])
    physical.CreateStaticFrictionAttr(params["static_friction"])
    physical.CreateRestitutionAttr(params["restitution"])

    def shape(obj, pos, color, angle=0):
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if angle:
            obj.AddRotateZOp().Set(float(angle))
        obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        Ph.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat, materialPurpose="physics")
        return obj

    def box(name, pos, size, color, angle=0):
        o = shape(G.Cube.Define(st, name), pos, color, angle)
        o.CreateSizeAttr(1.0)
        o.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))

    s = params["support_thickness_mm"] * 0.001
    w = params["wall_mm"] * 0.001
    base = params["base_mm"] * 0.001
    r, h = geom["radius_m"], geom["height_m"]
    require(0 < w < r / 2 and 0 < base < h / 2 and s > 0, "invalid assumptions")
    floor = geom["support_z_m"]
    foot = geom.get("foot_m", r)
    box(
        "/World/Support",
        [*geom["support_xy_m"], floor - s / 2],
        [*geom["support_size_m"], s],
        [0.19, 0.20, 0.21],
    )
    cup = G.Xform.Define(st, "/World/Vessel")
    cup.AddTranslateOp().Set(Gf.Vec3d(*geom["xy_m"], floor + geom.get("spawn_gap_m", 0.0008)))
    Ph.RigidBodyAPI.Apply(cup.GetPrim()).CreateRigidBodyEnabledAttr(True)
    Ph.MassAPI.Apply(cup.GetPrim()).CreateMassAttr(params["mass_kg"])
    bottom = shape(
        G.Cylinder.Define(st, "/World/Vessel/Bottom"), [0, 0, base / 2], [0.78, 0.72, 0.61]
    )
    bottom.CreateHeightAttr(base)
    bottom.CreateRadiusAttr(float(foot))
    count = 32
    for j in range(count):
        angle = j * 360 / count
        t = np.deg2rad(angle)
        if "foot_m" in geom:
            # Each wedge is individually convex. Never take a hull across the opening.
            points = []
            for rad, z in [(foot + (r - foot) * base / h, base), (r, h)]:
                for rr, da in [(rad, -1), (rad, 1), (rad - w, 1), (rad - w, -1)]:
                    phi = t + da * np.pi / count
                    points.append(
                        Gf.Vec3f(float(rr * np.cos(phi)), float(rr * np.sin(phi)), float(z))
                    )
            part = shape(
                G.Mesh.Define(st, f"/World/Vessel/Wall{j}"), [0, 0, 0], [0.55, 0.04, 0.025]
            )
            part.CreatePointsAttr(points)
            part.CreateSubdivisionSchemeAttr("none")
            part.CreateFaceVertexCountsAttr([4] * 6)
            part.CreateFaceVertexIndicesAttr(
                [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
            )
            Ph.MeshCollisionAPI.Apply(part.GetPrim()).CreateApproximationAttr("convexHull")
        else:
            box(
                f"/World/Vessel/Wall{j}",
                [(r - w / 2) * np.cos(t), (r - w / 2) * np.sin(t), (h + base) / 2],
                [w, 2 * r * np.tan(np.pi / count), h - base],
                [0.55, 0.04, 0.025],
                angle,
            )
    st.GetRootLayer().Save()


def build(cloud, config, out, station=None, masks=None):
    cfg = load(config)
    geom = infer(cloud, cfg)
    require((station is None) == (masks is None), "supply both station and masks")
    if station:
        from .anchor import refine, compose

        require(
            sha(masks / "vision.json") == load(cloud / "alignment.json")["sam_sha256"],
            "mismatched segmentation",
        )
        geom, review = refine(station, masks, cfg, geom)
        if cfg["anchor"].get("preserve_cad"):
            from .anchor import preserve

            geom = preserve(station, cfg, geom, review)
    out.mkdir(parents=True, exist_ok=False)
    author(out, geom, cfg["assumptions"])
    report = dict(
        geometry=geom,
        assumptions=cfg["assumptions"],
        source_sha256=sha(cloud / "points.npz"),
        config_sha256=sha(config),
        usd_sha256=sha(out / "asset.usda"),
        review_only=True,
        physical_authorization=False,
    )
    if station:
        compose(station, out, cfg)
        report.update(anchor=review, station_overlay_sha256=sha(out / "station.usda"))
    dump(out / "asset.json", report)
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ["cloud", "config", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--station", type=Path)
    p.add_argument("--masks", type=Path)
    args = p.parse_args()
    print(build(args.cloud, args.config, args.out, args.station, args.masks)["geometry"])
