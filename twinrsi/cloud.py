"""Review VGGT depth as an independent point cloud, optionally linked to SAM 2 masks."""

from pathlib import Path
import numpy as np
from .common import load, sha, require, dump, verify


def scale_points(E, poses):
    # Map the first predicted optical frame onto the first calibrated camera.
    center = -np.einsum("nji,nj->ni", E[:, :, :3], E[:, :, 3])
    rotation = poses[0, :3, :3] @ E[0, :, :3]
    observed = np.linalg.norm(poses[1, :3, 3] - poses[0, :3, 3])
    predicted = np.linalg.norm(center[1] - center[0])
    require(min(observed, predicted) > 1e-5, "degenerate camera baseline")
    scale = observed / predicted
    offset = poses[0, :3, 3] - scale * (rotation @ center[0])
    position = scale * center @ rotation.T + offset
    angle = []
    for e, t in zip(E, poses, strict=True):
        d = t[:3, :3].T @ rotation @ e[:, :3].T
        angle.append(float(np.rad2deg(np.arccos(np.clip((np.trace(d) - 1) * 0.5, -1, 1)))))
    diag = dict(
        scale_m_per_unit=float(scale),
        baseline_m=float(observed),
        center_residual_mm=(1000 * np.linalg.norm(position - poses[:, :3, 3], axis=1)).tolist(),
        rotation_residual_deg=angle,
    )
    return scale, rotation, offset, diag


def run(root, project, out, masks=None):
    from pxr import Usd, UsdGeom, Vt

    meta = load(root / "vision.json")
    require(meta["task"] == "vggt", "expected VGGT")
    verify(root, {"geometry.npz": meta["geometry_sha256"]})
    cfg = load(project / "project.json")
    job = load(project / "bundle/job.json")
    verify(project / "bundle", job["files"])
    require(sha(project / "project.json") == job["config_sha256"], "project changed")
    src = Usd.Stage.Open(str(project / "bundle/scene.usda"))
    poses = []
    for file in meta["views"]:
        name = Path(file).stem
        v = cfg["views"][name]
        require(sha(project / v["fit"]) == meta["inputs"][file], "use fit views only")
        prim = src.GetPrimAtPath(v["path"])
        poses.append(
            np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(prim)).T
            @ np.diag([1, -1, -1, 1])
        )
    geo = np.load(root / "geometry.npz", allow_pickle=False)
    scale, rotation, offset, diag = scale_points(geo["world_to_cv"].astype(float), np.stack(poses))
    valid = geo["valid"]
    xyz = geo["xyz"][valid] * scale @ rotation.T + offset
    rgb = geo["rgb"][valid]
    out.mkdir(parents=True, exist_ok=False)
    data = dict(xyz_m=xyz, rgb=rgb, source_view=np.where(valid)[0])
    if masks:
        sam = load(masks / "vision.json")
        parts = []
        for v, file in enumerate(meta["views"]):
            require(
                sam["task"] == "sam2" and sam["inputs"][file] == meta["inputs"][file],
                "not the same source images",
            )
            entry = sam["views"][file]
            verify(masks, {entry["file"]: entry["sha256"]})
            m = np.load(masks / entry["file"], allow_pickle=False)["masks"]
            y, x = np.nonzero(valid[v])
            y = ((y + 0.5) * m.shape[1] / valid.shape[1]).astype(int)
            x = ((x + 0.5) * m.shape[2] / valid.shape[2]).astype(int)
            # Smallest retained proposal takes priority in overlapping regions.
            labels = np.full(len(x), -1, dtype=int)
            for j, inst in enumerate(m):
                labels[inst[y, x]] = j
            parts.append(labels)
        data["instance_in_view"] = np.concatenate(parts)
        diag.update(
            points_with_mask=int(np.sum(data["instance_in_view"] >= 0)),
            sam_sha256=sha(masks / "vision.json"),
        )
    np.savez_compressed(out / "points.npz", **data)
    stage = Usd.Stage.CreateNew(str(out / "review.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    obj = UsdGeom.Points.Define(stage, "/Review")
    stage.SetDefaultPrim(obj.GetPrim())
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz, np.float32)))
    obj.CreateDisplayColorAttr(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray((rgb / 255.0) ** 2.2, np.float32))
    )
    obj.CreateWidthsAttr([0.002])
    obj.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    stage.GetRootLayer().Save()
    diag.update(
        points=len(xyz),
        source_views=meta["views"],
        review_only=True,
        physical_authorization=False,
        geometry_sha256=meta["geometry_sha256"],
        job_sha256=sha(project / "bundle/job.json"),
    )
    dump(out / "alignment.json", diag)
    from .viewer import write

    write(out)
    return diag


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "project", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--masks", type=Path)
    a = p.parse_args()
    print(run(a.root, a.project, a.out, a.masks))
