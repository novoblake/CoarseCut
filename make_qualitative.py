#!/usr/bin/env python3
"""
Qualitative figure generator for the paper.

Saves a grid of [input | ground truth | CoarseCut segmentation] rows for a
chosen set of VOC val images, plus per-image PNGs. Segmentation is shown with
a stable random colormap over segment ids (class-agnostic view) -- this is the
figure that shows coarsening preserves object boundaries.

Usage:
  python make_qualitative.py --voc-root ./data \
      --indices 3 7 12 20 33 --rounds 3 --out figs/qualitative
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coarsecut.pipeline import Dinov2Features, run_coarsecut


# VOC official 21-class colormap (background + 20 classes)
def voc_cmap(n=256):
    def bitget(v, i): return (v >> i) & 1
    cmap = np.zeros((n, 3), np.uint8)
    for i in range(n):
        r = g = b = 0; c = i
        for j in range(8):
            r |= bitget(c, 0) << (7 - j)
            g |= bitget(c, 1) << (7 - j)
            b |= bitget(c, 2) << (7 - j)
            c >>= 3
        cmap[i] = [r, g, b]
    return cmap


def seg_colormap(n_seg, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.integers(40, 230, size=(n_seg, 3), dtype=np.uint8)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", required=True)
    ap.add_argument("--indices", type=int, nargs="+",
                    default=[3, 7, 12, 20, 33])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--target-ratio", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--max-segments", type=int, default=30)
    ap.add_argument("--model", default="dinov2_vitb14")
    ap.add_argument("--input-size", type=int, default=896)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="figs/qualitative")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.datasets import VOCSegmentation

    os.makedirs(args.out, exist_ok=True)
    ds = VOCSegmentation(args.voc_root, year="2012", image_set="val",
                         download=False)
    ext = Dinov2Features(args.model, args.input_size, args.device)
    cmap = voc_cmap()

    idxs = [i for i in args.indices if i < len(ds)]
    fig, axes = plt.subplots(len(idxs), 3, figsize=(9, 3 * len(idxs)))
    if len(idxs) == 1:
        axes = axes[None]

    for row, k in enumerate(idxs):
        img, gt = ds[k]
        img = np.asarray(img.convert("RGB"))
        gt = np.asarray(gt, np.int64)
        out = run_coarsecut(img, ext, method="tascs", rounds=args.rounds,
                          target_ratio=args.target_ratio, tau=args.tau,
                          max_segments=args.max_segments)
        # upsample segment map to image size
        seg = out.patch_seg
        ri = (np.arange(img.shape[0]) * seg.shape[0] / img.shape[0]).astype(int)
        ci = (np.arange(img.shape[1]) * seg.shape[1] / img.shape[1]).astype(int)
        seg_full = seg[ri][:, ci]
        seg_rgb = seg_colormap(int(seg.max()) + 1)[seg_full]

        gt_vis = gt.copy(); gt_vis[gt_vis == 255] = 0
        gt_rgb = cmap[gt_vis]

        for col, (im, ttl) in enumerate([(img, "Input"),
                                         (gt_rgb, "Ground Truth"),
                                         (seg_rgb, f"CoarseCut R={args.rounds} "
                                                   f"({out.n_segments} seg, "
                                                   f"{out.coarse.num_nodes} nodes)")]):
            axes[row, col].imshow(im)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(ttl, fontsize=11)

        # also save individual panels for the paper
        from PIL import Image
        Image.fromarray(img).save(f"{args.out}/img_{k}.png")
        Image.fromarray(gt_rgb).save(f"{args.out}/gt_{k}.png")
        Image.fromarray(seg_rgb).save(f"{args.out}/seg_{k}.png")
        print(f"[{k}] {out.n_segments} segs, {out.coarse.num_nodes} nodes")

    plt.tight_layout()
    grid = f"{args.out}/grid_R{args.rounds}.png"
    plt.savefig(grid, dpi=150, bbox_inches="tight")
    print(f"\nsaved grid -> {grid}")
    print(f"individual panels -> {args.out}/[img|gt|seg]_*.png")


if __name__ == "__main__":
    main()
