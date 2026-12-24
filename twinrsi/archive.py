"""Read existing PiPER recordings, with the offline FK code of the source project."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image
from .common import load, dump, sha, require


def episodes(bench):
    cfg = load(bench / "configs/narcissus/piper.json")
    for split, ids in cfg["camera_split"].items():
        for idx in ids:
            p = bench / f"outputs/narcissus/frames/ep_{idx}/poses.npz"
            yield split, idx, p


def traces(bench, dest):
    dest.mkdir(parents=True, exist_ok=False)
    groups = []
    joints = [i for i in range(14) if i not in [6, 13]]
    for split, idx, p in episodes(bench):
        data = np.load(p, allow_pickle=False)
        f = dest / f"ep_{idx}.npz"
        np.savez(
            f, t=data["time_s"], command=data["sent"][:, joints], actual=data["actual"][:, joints]
        )
        groups.append(dict(split=split, file=f.name, sha256=sha(f), source_sha256=sha(p)))
    dump(
        dest / "manifest.json",
        dict(
            episodes=groups,
            settings=dict(hz=10, interp_hz=50, speed_percent=50),
            units="rad",
            channels=[f"{s}_j{i}" for s in ("left", "right") for i in range(1, 7)],
            # recorded 2026-11-22/23: the coffee machine, the cups and the button stylus came later
            absent=["/World/Coffee", "/World/Observed", "/World/robot/right_gripper_base/Stylus"],
        ),
    )


def robot(bench, masks, dest, *, fusion=False):
    from pxr import Usd

    for path in ("src", "tools/modeling", "tools/evaluation"):
        sys.path.insert(0, str(bench / path))
    import align_robot as ar

    cfg = load(bench / "configs/narcissus/piper.json")
    top = bench / cfg["top"]
    info = load(top / "health.json")["cameras"]["cam_high"]
    scene = bench / "usd/studio_measured.usdc"
    st = Usd.Stage.Open(str(scene))
    meshes = ar.visuals(st)
    rig = ar.Rig(mattinata=True)
    prior = ar.camera_matrix(ar.camera_local(st, "cam_high"), ar.plane(top, "cam_high", info))
    dest.mkdir(parents=True, exist_ok=False)
    verts = []
    faces = []
    labels = []
    total = 0
    for i, (x, f) in enumerate(meshes.values()):
        verts.append(x)
        faces.append(f + total)
        labels.append(np.full(len(x), i))
        total += len(x)
    np.savez(
        dest / "mesh.npz",
        vertices=np.vstack(verts),
        faces=np.vstack(faces),
        link=np.concatenate(labels),
    )
    vision = load(masks / "vision.json")
    rows = []
    for split, idx, p in episodes(bench):
        with np.load(p, allow_pickle=False) as data:
            samples = data["samples"][[6, 14, 21] if fusion and split == "test" else [4, 12, 19]]
            links = rig.fk(data["actual"][samples])
        for j, k in enumerate(samples):
            key = f"{split}_{idx}_{k}"
            path = p.parent / f"cam_high_{k}.png"
            entry = vision["views"][key + ".png"]
            pred = masks / entry["file"]
            require(
                sha(path) == vision["inputs"][key + ".png"] and sha(pred) == entry["sha256"],
                "image or mask changed",
            )
            # A station-specific appearance prior selects dark instances without using CAD.
            im = np.asarray(Image.open(path).convert("RGB"), float)
            dark = im.mean(-1) < 92
            observed = np.zeros_like(dark)
            for mask in np.load(pred, allow_pickle=False)["masks"]:
                y, x = np.where(mask)
                if len(x) > 500 and np.ptp(y) > 32 and np.mean(dark[mask]) > 0.65:
                    observed |= mask
            if fusion:
                # A dark connected region can recover a second arm missing from SAM.
                # Use the bench appearance prior, not the projected silhouette.
                import cv2

                color_prior = ar.body_mask(im[..., ::-1], "cam_high").astype(bool)
                supported = cv2.dilate(color_prior.astype("uint8"), np.ones((11, 11), np.uint8))
                observed = color_prior | (observed & supported.astype(bool))
            tf = np.stack([links[name][j] for name in meshes])
            file = dest / (key + ".npz")
            np.savez_compressed(file, mask=observed, world_from_link=tf)
            rows.append(
                dict(
                    file=file.name,
                    sha256=sha(file),
                    split=split,
                    episode=idx,
                    image_sha256=sha(path),
                    pose_sha256=sha(p),
                )
            )
    dump(
        dest / "dataset.json",
        dict(
            mask_method="dark+sam2" if fusion else "sam2",
            intrinsics=info["intrinsics"],
            world_from_cv=prior.tolist(),
            mesh_sha256=sha(dest / "mesh.npz"),
            frames=rows,
            vision_sha256=sha(masks / "vision.json"),
            usd_sha256=sha(scene),
            links=list(meshes),
        ),
    )


def stills(bench, dest, fusion):
    import shutil

    dest.mkdir(parents=True, exist_ok=False)
    for split, idx, p in episodes(bench):
        with np.load(p, allow_pickle=False) as data:
            samples = data["samples"][[6, 14, 21] if fusion and split == "test" else [4, 12, 19]]
        for k in samples:
            shutil.copyfile(p.parent / f"cam_high_{k}.png", dest / f"{split}_{idx}_{k}.png")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--masks", type=Path)
    p.add_argument("--fusion", action="store_true")
    p.add_argument("--stills", action="store_true")
    a = p.parse_args()
    if a.stills:
        require(not a.masks, "choose --stills or --masks")
        stills(a.bench.resolve(), a.dest, a.fusion)
    elif a.masks:
        robot(a.bench.resolve(), a.masks, a.dest, fusion=a.fusion)
    else:
        traces(a.bench.resolve(), a.dest)
