#!/usr/bin/env python3
"""
Diagnose low VOC mIoU. Runs four isolating probes on a few images and prints
a short report telling you WHICH stage is broken, so you don't guess.

  P1 GT SANITY      are GT labels read as class indices (0-20,255)?
  P2 ORACLE mIoU    best-possible mIoU if every segment took its majority GT
                    class -> upper bound of the segmentation given the graph.
                    (isolates segmentation quality from the k-means/Hungarian
                     mapping step)
  P3 REGISTER       fine-graph oracle mIoU with dinov2_vitb14 vs *_reg
                    -> does removing artifact tokens fix it?
  P4 AFFINITY       distribution of edge weights (are classes separable?)

Usage:
  python diagnose_miou.py --voc-root ./data --limit 12
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coarsecut.pipeline import Dinov2Features, run_coarsecut
from coarsecut.coarsen import lattice_edges, _semantic_affinity, _from_labels
from coarsecut.ncut import quotient_affinity, recursive_ncut, lift_labels


def oracle_miou(seg_map, gt, n_cls=21):
    """Upper-bound mIoU: each segment assigned its majority GT class."""
    ri = (np.arange(gt.shape[0]) * seg_map.shape[0] / gt.shape[0]).astype(int)
    ci = (np.arange(gt.shape[1]) * seg_map.shape[1] / gt.shape[1]).astype(int)
    up = seg_map[ri][:, ci]
    pred = np.zeros_like(gt)
    for s in np.unique(up):
        m = up == s
        vals = gt[m]; vals = vals[vals != 255]
        if vals.size:
            pred[m] = np.bincount(vals, minlength=n_cls).argmax()
    inter = np.zeros(n_cls); union = np.zeros(n_cls)
    valid = gt != 255
    for c in range(n_cls):
        p, g = (pred == c) & valid, (gt == c) & valid
        inter[c] = (p & g).sum(); union[c] = (p | g).sum()
    present = union > 0
    return float((inter[present] / union[present]).mean()) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from torchvision.datasets import VOCSegmentation
    ds = VOCSegmentation(args.voc_root, year="2012", image_set="val",
                         download=False)
    n = min(args.limit, len(ds))

    # ---- P1: GT sanity --------------------------------------------------
    print("=" * 70)
    _, gt0 = ds[0]
    gt0 = np.asarray(gt0)
    uniq = np.unique(gt0)
    print(f"P1 GT SANITY: shape={gt0.shape}, dtype={gt0.dtype}")
    print(f"   unique values = {uniq[:12]}{'...' if uniq.size>12 else ''}")
    ok_gt = gt0.ndim == 2 and uniq.max() <= 255 and set(uniq).issubset(set(range(21))|{255})
    print(f"   -> {'OK (class indices)' if ok_gt else 'BROKEN: not 0-20/255 label map!'}")

    # ---- P2 + P3: oracle mIoU, plain vs register ------------------------
    for tag, model in [("plain ", "dinov2_vitb14"),
                       ("reg   ", "dinov2_vitb14_reg")]:
        try:
            ext = Dinov2Features(model, 896, args.device)
        except Exception as e:
            print(f"\nP3 {model}: could not load ({e}); skipping")
            continue
        H, W = ext.hw
        orc_fine, orc_coarse, aff_med = [], [], []
        for k in range(n):
            img, gt = ds[k]
            img = np.asarray(img.convert("RGB")); gt = np.asarray(gt, np.int64)
            feats = ext(img)
            # affinity distribution on the lattice
            E = lattice_edges(H, W, 8)
            s = _semantic_affinity(feats, E, 4.0)
            aff_med.append(np.median(s))
            # fine oracle
            fine = _from_labels(feats, np.arange(H*W), H, W)
            Wf = quotient_affinity(fine, H, W)
            sf = recursive_ncut(Wf, tau=0.35, max_segments=30, mass=fine.mass)
            orc_fine.append(oracle_miou(lift_labels(fine, sf, H, W), gt))
            # coarsecut oracle
            out = run_coarsecut(img, ext, method="tascs", rounds=3,
                              target_ratio=0.125, tau=0.35, max_segments=30)
            orc_coarse.append(oracle_miou(out.patch_seg, gt))
        print(f"\nP2/P3 [{tag}] oracle mIoU  fine={np.median(orc_fine):5.1f}  "
              f"coarsecut={np.median(orc_coarse):5.1f}   "
              f"median lattice affinity={np.median(aff_med):.3f}")
        print(f"        (oracle = segmentation quality ceiling; if this is low,"
              f" the GRAPH is the problem, not the k-means mapping)")

    print("=" * 70)
    print("READING THE RESULT:")
    print(" - oracle fine mIoU >~45  -> segmentation is fine; your k-means/")
    print("   Hungarian MAPPING in eval is the bug (P2 >> reported mIoU).")
    print(" - oracle jumps plain->reg -> artifact tokens were the problem;")
    print("   switch to *_reg everywhere.")
    print(" - oracle low for BOTH, affinity median very high (>0.6) -> affinity")
    print("   too flat; raise alpha / lower tau.")


if __name__ == "__main__":
    main()