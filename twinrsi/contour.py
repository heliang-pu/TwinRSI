"""Multi-pose CAD silhouette fit for a stationary camera with a known vertical and height."""

from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from .common import load, sha, dump, require, verify
from .scene import rigid


def edge(mask):
    m = mask.astype("uint8")
    outline = m - cv2.erode(m, np.ones((3, 3), "uint8"))
    outline[:2] = outline[-2:] = 0
    outline[:, :2] = outline[:, -2:] = 0
    require(outline.any(), "empty silhouette")
    return outline.astype(bool)


def distance(e):
    return cv2.distanceTransform((~e).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def pose(prior, delta):
    x, y, d = delta
    c, s = np.cos(np.deg2rad(d)), np.sin(np.deg2rad(d))
    p = prior.copy()
    p[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ p[:3, :3]
    p[:2, 3] += [x * 0.001, y * 0.001]
    return p


def raster(surface, P, rays):
    origins = np.broadcast_to(P[:3, 3], rays.shape)
    buf = surface.cast_rays(
        np.ascontiguousarray(np.concatenate([origins, rays @ P[:3, :3].T], -1), dtype=np.float32),
        nthreads=1,
    )
    z = buf["t_hit"].numpy()
    mask = np.isfinite(z)
    e = edge(mask)
    pts = (rays[e] * z[e, None]) @ P[:3, :3].T + P[:3, 3]
    return mask, e, pts


def fit(frames, prior, rays, k):
    fx, fy, cx, cy = k
    delta = np.zeros(3)
    log = []
    for width in (24, 16, 10, 7, 5, 4, 3, 3):
        matches = []
        for name, surf, mask, e, field in frames:
            _, _, xyz = raster(surf, pose(prior, delta), rays)
            matches.append((xyz[::3], field))

        def residual(x):
            P = pose(prior, x)
            out = []
            for xyz, field in matches:
                q = (xyz - P[:3, 3]) @ P[:3, :3]
                uv = q[:, :2] / q[:, 2:] * [fx, fy] + [cx, cy]
                # Continuous bilinear residual for finite differences.
                h, w = field.shape
                u, v = np.clip(uv, [0, 0], [w - 1.001, h - 1.001]).T
                i = u.astype(int)
                j = v.astype(int)
                a = u - i
                b = v - j
                d = (1 - b) * ((1 - a) * field[j, i] + a * field[j, i + 1]) + b * (
                    (1 - a) * field[j + 1, i] + a * field[j + 1, i + 1]
                )
                out.append(d + np.hypot(uv[:, 0] - u, uv[:, 1] - v))
            return np.concatenate(out)

        fit = least_squares(
            residual,
            delta,
            bounds=([-55, -55, -10], [55, 55, 10]),
            loss="cauchy",
            f_scale=width,
            x_scale=[10, 10, 1],
            max_nfev=25,
        )
        delta = fit.x
        log.append(
            dict(
                scale_px=width,
                delta_mm_mm_deg=delta.tolist(),
                median_px=float(np.median(abs(fit.fun))),
            )
        )
    return pose(prior, delta), log


def evaluate(frames, cam, rays):
    rows = []
    for name, surf, mask, e, field in frames:
        m, b, _ = raster(surf, cam, rays)
        d = np.concatenate([field[b], distance(b)[e]])
        rows.append(
            dict(
                frame=name,
                median_px=float(np.median(d)),
                p95_px=float(np.percentile(d, 95)),
                iou=float(np.sum(m & mask) / np.sum(m | mask)),
            )
        )
    return dict(
        n=len(rows),
        frames=rows,
        median_px=float(np.median([r["median_px"] for r in rows])),
        mean_iou=float(np.mean([r["iou"] for r in rows])),
        worst=max(rows, key=lambda r: r["p95_px"]),
    )


def run(root, out, reference=None):
    import open3d as o3

    cv2.setNumThreads(1)
    cfg = load(root / "dataset.json")
    verify(
        root, {"mesh.npz": cfg["mesh_sha256"], **{r["file"]: r["sha256"] for r in cfg["frames"]}}
    )
    mesh = np.load(root / "mesh.npz", allow_pickle=False)
    vertices, labels, faces = mesh["vertices"], mesh["link"], mesh["faces"]
    prior = rigid(cfg["world_from_cv"])
    k = cfg["intrinsics"]
    fx, fy, cx, cy = k
    require(min(fx, fy) > 0, "invalid intrinsics")
    groups = {k: [] for k in ["fit", "validation", "test"]}
    refused = []
    episodes = {}
    images = set()
    rays = None
    out.mkdir(parents=True, exist_ok=False)
    for row in cfg["frames"]:
        split = row["split"]
        name = row["file"]
        require(
            episodes.setdefault(row["episode"], split) == split
            and row["image_sha256"] not in images,
            "duplicate or overlapping frames",
        )
        images.add(row["image_sha256"])
        data = np.load(root / name, allow_pickle=False)
        mask = data["mask"].astype(bool)
        if rays is None:
            y, x = np.indices(mask.shape)
            rays = np.stack([(x - cx) / fx, (y - cy) / fy, np.ones_like(y)], -1)
        require(mask.shape == rays.shape[:2], "inconsistent image sizes")
        if not 0.015 <= mask.mean() <= 0.75:
            refused.append(
                dict(file=name, split=split, reason="mask coverage", fraction=float(mask.mean()))
            )
            continue
        mats = np.stack([rigid(m) for m in data["world_from_link"]])
        xyz = np.einsum("nij,nj->ni", mats[labels, :3, :3], vertices) + mats[labels, :3, 3]
        surf = o3.t.geometry.RaycastingScene(nthreads=1)
        surf.add_triangles(
            np.ascontiguousarray(xyz, np.float32), np.ascontiguousarray(faces, np.uint32)
        )
        e = edge(mask)
        groups[split].append((name, surf, mask, e, distance(e)))
    require(min(map(len, groups.values())) >= 2, "insufficient masks")
    candidate, log = fit(groups["fit"], prior, rays, k)
    dump(out / "proposal.json", dict(world_from_cv=candidate.tolist(), trace=log))
    result = dict(
        dataset_sha256=sha(root / "dataset.json"),
        refused=refused,
        fit_n=len(groups["fit"]),
        total=len(images),
        simulation_only=True,
        physical_authorization=False,
    )
    for split in ["validation", "test"]:
        before, after = [evaluate(groups[split], p, rays) for p in (prior, candidate)]
        result[split] = dict(
            baseline=before,
            candidate=after,
            improved=after["median_px"] < before["median_px"]
            and after["mean_iou"] >= before["mean_iou"],
        )
        print(
            split,
            before["median_px"],
            after["median_px"],
            before["mean_iou"],
            after["mean_iou"],
            flush=True,
        )
    if reference is not None:
        existing = rigid(load(reference)["pose_cv_m"])
        result["reference_sha256"] = sha(reference)
        for split in ("validation", "test"):
            ref = evaluate(groups[split], existing, rays)
            result[split]["existing"] = ref
            cand = result[split]["candidate"]
            result[split]["improved"] &= (
                cand["median_px"] < ref["median_px"] and cand["mean_iou"] >= ref["mean_iou"]
            )
    result["accepted"] = all(result[s]["improved"] for s in ["validation", "test"])
    result["world_from_cv"] = (
        candidate if result["accepted"] else (existing if reference is not None else prior)
    ).tolist()
    dump(out / "result.json", result)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    run(a.root, a.out, a.reference)
