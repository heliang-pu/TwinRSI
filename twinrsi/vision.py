"""Optional CUDA worker. Only user-selected stills are passed to the models."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from .common import dump, require, sha


def segment(a, paths):
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    net = build_sam2(a.config, str(a.weights), device="cuda")
    auto = SAM2AutomaticMaskGenerator(
        net,
        points_per_side=a.grid,
        points_per_batch=32,
        pred_iou_thresh=0.76,
        stability_score_thresh=0.9,
    )
    records = {}
    for p in paths:
        image = np.asarray(Image.open(p).convert("RGB"))
        proposals = sorted(auto.generate(image), key=lambda r: -r["area"])
        proposals = [r for r in proposals if r["area"] >= a.min_area]
        masks = np.zeros((len(proposals), *image.shape[:2]), dtype=bool)
        meta = []
        for i, r in enumerate(proposals):
            masks[i] = r["segmentation"]
            meta.append({k: r[k] for k in ("bbox", "area", "predicted_iou", "stability_score")})
        name = p.stem + ".npz"
        np.savez_compressed(a.out / name, masks=masks)
        records[p.name] = dict(file=name, sha256=sha(a.out / name), instances=meta)
        print(p.name, len(meta), flush=True)
    return dict(views=records, config=a.config, grid=a.grid, min_area=a.min_area)


def reconstruct(a, paths):
    import torch
    from safetensors.torch import load_file
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.load_fn import load_and_preprocess_images

    require(
        len(paths) >= 2 and len(set(map(sha, paths))) == len(paths),
        "need distinct views of one static scene",
    )
    require(len({Image.open(p).size for p in paths}) == 1, "use equal image dimensions")
    w, h = Image.open(paths[0]).size
    require(w >= h, "landscape views required to avoid crop")
    model = VGGT().eval()
    model.load_state_dict(load_file(str(a.weights)), strict=True)
    model.cuda()
    image = load_and_preprocess_images([str(p) for p in paths], mode="crop").cuda()
    pred = model(image)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"].float(), image.shape[-2:])

    def arr(v):
        return v[0].detach().float().cpu().numpy()

    depth = arr(pred["depth"])[..., 0]
    conf = arr(pred["depth_conf"])
    E, K = arr(extr), arr(intr)
    rgb = np.rint(image.permute(0, 2, 3, 1).cpu().numpy() * 255).astype("uint8")
    y, x = np.indices(depth.shape[1:])
    uv = np.stack([x, y, np.ones_like(x)], -1)
    xyz = []
    for z, k, e in zip(depth, K, E, strict=True):
        camera = (uv @ np.linalg.inv(k).T) * z[..., None]
        xyz.append((camera - e[:, 3]) @ e[:, :3])
    xyz = np.asarray(xyz, np.float32)
    keep = np.isfinite(xyz).all(-1) & (depth > 0) & np.isfinite(conf)
    keep &= conf >= np.quantile(conf[keep], a.quantile)
    require(keep.any(), "no usable predictions")
    np.savez_compressed(
        a.out / "geometry.npz",
        xyz=xyz,
        depth=depth,
        confidence=conf,
        valid=keep,
        world_to_cv=E,
        intrinsics=K,
        rgb=rgb,
    )
    return dict(
        views=[p.name for p in paths],
        frame="VGGT arbitrary scale",
        size=[int(depth.shape[2]), int(depth.shape[1])],
        confidence_quantile=a.quantile,
        valid_points=int(keep.sum()),
        geometry_sha256=sha(a.out / "geometry.npz"),
    )


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["sam2", "vggt"])
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    p.add_argument("--grid", type=int, default=20)
    p.add_argument("--min-area", type=int, default=150)
    p.add_argument("--quantile", type=float, default=0.4)
    a = p.parse_args()
    import torch

    require(len({q.stem for q in a.images}) == len(a.images), "duplicate frame names")
    require(torch.cuda.is_available(), "CUDA required")
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        weights=sha(a.weights),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        task=a.task,
        inputs={q.name: sha(q) for q in a.images},
    )
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = (segment if a.task == "sam2" else reconstruct)(a, a.images)
    dump(a.out / "vision.json", dict(**meta, **result))
    print("TWINRSI_VISION_DONE", a.task, len(a.images), flush=True)


if __name__ == "__main__":
    main()
