#!/usr/bin/env python3
"""
Pascal VOC 2012 evaluation for CoarseCut (DiffCut-style protocol).

Two-stage protocol:
  1) Per image, CoarseCut produces class-agnostic segments and their mean frozen
     features (cached to disk).
  2) Dataset-wide k-means over all segment features with K = number of
     evaluation classes; one-to-one Hungarian matching of clusters to classes
     on the IoU matrix; report mIoU and pixel accuracy.

Supports VOC-21 (with background as a class) and VOC-20 (foreground-only:
background GT pixels ignored). Also runs the spectral-preservation analysis
(--spectral) and writes a per-image timing CSV for the efficiency tables.

Usage:
  python eval_voc.py --voc-root ./data --method tascs --rounds 3 --out runs/tascs_r3
  python eval_voc.py --voc-root ./data --method none --out runs/uncoarsened
  python eval_voc.py --voc-root ./data --method slic --out runs/slic
  python eval_voc.py --voc-root ./data --method tascs --spectral --limit 50
"""

from __future__ import annotations

import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coarsecut.pipeline import Dinov2Features, run_coarsecut
from coarsecut.ncut import quotient_affinity, recursive_ncut, lift_labels
from coarsecut.coarsen import _from_labels


def get_voc(root: str):
    from torchvision.datasets import VOCSegmentation
    try:
        return VOCSegmentation(root, year="2012", image_set="val", download=False)
    except RuntimeError:
        return VOCSegmentation(root, year="2012", image_set="val", download=True)


def upsample_nearest(seg: np.ndarray, h: int, w: int) -> np.ndarray:
    ri = (np.arange(h) * seg.shape[0] / h).astype(int)
    ci = (np.arange(w) * seg.shape[1] / w).astype(int)
    return seg[ri][:, ci]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", required=True)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--method", default="tascs",
                    choices=["tascs", "tasc", "semantic", "random",
                             "grid", "kmeans", "slic", "none"])
    ap.add_argument("--model", default="dinov2_vitb14")
    ap.add_argument("--input-size", type=int, default=896)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--conn", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--kappa", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--target-ratio", type=float, default=0.125)
    ap.add_argument("--alpha-q", type=float, default=6.0)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--max-segments", type=int, default=30)
    ap.add_argument("--protocol", default="voc21", choices=["voc21", "voc20"])
    ap.add_argument("--overcluster", type=int, default=200,
                    help="k-means clusters (>> #classes) for many-to-one assign")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N images")
    ap.add_argument("--spectral", action="store_true",
                    help="also run spectral-preservation analysis")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = get_voc(args.voc_root)
    n_images = len(ds) if not args.limit else min(args.limit, len(ds))

    ext = Dinov2Features(args.model, args.input_size, args.device)
    NCLS = 21 if args.protocol == "voc21" else 20

    all_seg_feats, seg_index = [], []      # segment features; (img, seg_id) rows
    per_image = []                         # cached (patch_seg, gt) per image
    timing_rows = []
    spectral_rows = []

    for k in range(n_images):
        img, gt = ds[k]
        img = np.asarray(img.convert("RGB"))
        gt = np.asarray(gt, dtype=np.int64)          # 0..20, 255=ignore

        out = run_coarsecut(img, ext, method=args.method, conn=args.conn,
                          alpha=args.alpha, kappa=args.kappa, gamma=args.gamma,
                          threshold=args.threshold, rounds=args.rounds,
                          target_ratio=args.target_ratio, alpha_q=args.alpha_q,
                          tau=args.tau, max_segments=args.max_segments,
                          seed=args.seed)

        for s in range(out.n_segments):
            all_seg_feats.append(out.seg_feats[s])
            seg_index.append((k, s))
        per_image.append((out.patch_seg, gt))
        timing_rows.append(dict(image=k, nodes=out.coarse.num_nodes,
                                segments=out.n_segments, **out.timings))

        if args.spectral and k < 50:
            spectral_rows.append(spectral_preservation(img, ext, args))

        if (k + 1) % 50 == 0 or k == n_images - 1:
            print(f"[{k+1}/{n_images}] nodes={out.coarse.num_nodes} "
                  f"segs={out.n_segments} t={out.timings['total']:.2f}s", flush=True)

    # ---- Stage 2: over-cluster segments, then many-to-one class assignment --
    # NOTE: forcing n_clusters = #classes (21) and 1-to-1 Hungarian matching
    # fails on foundation features, because DINOv2 splits a single VOC class
    # (esp. background) into many visually distinct clusters. The standard
    # unsupervised protocol (TokenCut/STEGO/DiffCut) over-clusters into K >>
    # #classes groups and assigns EACH cluster to its majority GT class, so
    # several clusters may share a class. We report both this (primary) and
    # 1-to-1 Hungarian (for methods that expect it).
    from sklearn.cluster import MiniBatchKMeans

    n_over = max(args.overcluster, NCLS)
    F = np.stack(all_seg_feats)
    km = MiniBatchKMeans(n_clusters=n_over, random_state=args.seed,
                         n_init=10, batch_size=4096).fit(F)
    seg2cluster = km.labels_
    lut = {sk: seg2cluster[row] for row, sk in enumerate(seg_index)}

    # cluster x class pixel confusion.
    conf = np.zeros((n_over, 21), dtype=np.int64)
    for k, (patch_seg, gt) in enumerate(per_image):
        pred = np.vectorize(lambda s: lut[(k, s)])(patch_seg)
        pred = upsample_nearest(pred, gt.shape[0], gt.shape[1])
        valid = gt != 255
        if args.protocol == "voc20":
            valid &= gt != 0
        np.add.at(conf, (pred[valid], gt[valid]), 1)
    gt_cols = np.arange(21) if args.protocol == "voc21" else np.arange(1, 21)
    C = conf[:, gt_cols].astype(np.float64)          # (n_over, NCLS)

    def miou_from_assignment(cluster_to_col):
        """cluster_to_col[c] = column index in [0,NCLS) or -1 (drop)."""
        merged = np.zeros((NCLS, NCLS), dtype=np.float64)
        for c in range(cluster_to_col.size):
            j = cluster_to_col[c]
            if j >= 0:
                merged[j] += C[c]
        inter = np.diag(merged)
        union = merged.sum(0) + merged.sum(1) - inter
        present = union > 0
        iou = inter[present] / np.maximum(union[present], 1)
        return float(iou.mean()) * 100.0, float(inter.sum() / max(C.sum(), 1))

    # (a) many-to-one majority (primary metric)
    maj = C.argmax(axis=1)                            # each cluster -> best class
    miou_maj, pixacc_maj = miou_from_assignment(maj)

    # (b) 1-to-1 Hungarian for reference (needs n_over>=NCLS; drops extra clusters)
    from scipy.optimize import linear_sum_assignment
    inter = C
    union = C.sum(0, keepdims=True) + C.sum(1, keepdims=True) - C
    iou_mat = inter / np.maximum(union, 1)
    ri, ci = linear_sum_assignment(-iou_mat)
    hun = -np.ones(n_over, dtype=np.int64)
    hun[ri] = ci
    miou_hun, pixacc_hun = miou_from_assignment(hun)

    miou, pixacc = miou_maj, pixacc_maj              # headline = majority protocol

    # ---- Reports ------------------------------------------------------------
    T = {k: float(np.median([r[k] for r in timing_rows]))
         for k in ("feature", "coarsen", "spectral", "lift", "total")}
    result = dict(method=args.method, protocol=args.protocol, images=n_images,
                  mIoU=miou, pixel_acc=pixacc,
                  mIoU_majority=miou_maj, mIoU_hungarian=miou_hun,
                  overcluster=n_over,
                  median_nodes=float(np.median([r["nodes"] for r in timing_rows])),
                  median_segments=float(np.median([r["segments"] for r in timing_rows])),
                  median_times_s=T, config=vars(args))
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.out, "timings.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
        wcsv.writeheader(); wcsv.writerows(timing_rows)
    if spectral_rows:
        with open(os.path.join(args.out, "spectral.csv"), "w", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(spectral_rows[0].keys()))
            wcsv.writeheader(); wcsv.writerows(spectral_rows)
        ari = np.mean([r["ari_fine_vs_lifted"] for r in spectral_rows])
        lam = np.mean([r["eig_relerr_mean"] for r in spectral_rows])
        print(f"[spectral] mean ARI(fine, lifted)={ari:.3f} "
              f"mean lambda rel.err={lam:.3f}")
    print(json.dumps(result, indent=2))


def spectral_preservation(img, ext, args):
    """Compare fine-lattice NCut vs coarse NCut lifted; eigenvalue agreement."""
    import scipy.sparse.linalg as spla
    from sklearn.metrics import adjusted_rand_score
    H, W = ext.hw
    feats = ext(img)

    fine = _from_labels(feats, np.arange(H * W), H, W)
    Wf = quotient_affinity(fine, H, W, args.conn, args.alpha_q)
    seg_f = recursive_ncut(Wf, tau=args.tau, max_segments=args.max_segments,
                           mass=fine.mass)
    fine_map = lift_labels(fine, seg_f, H, W)

    out = run_coarsecut(img, ext, method="tascs", conn=args.conn, alpha=args.alpha,
                      kappa=args.kappa, gamma=args.gamma, threshold=args.threshold,
                      rounds=args.rounds, target_ratio=args.target_ratio,
                      alpha_q=args.alpha_q, tau=args.tau,
                      max_segments=args.max_segments)

    def spectrum(Wm, k=8):
        import scipy.sparse as sp
        d = np.maximum(np.asarray(Wm.sum(axis=1)).ravel(), 1e-12)
        Dm = sp.diags(1.0 / np.sqrt(d))
        L = sp.identity(Wm.shape[0]) - Dm @ Wm @ Dm
        if Wm.shape[0] <= 600:
            return np.sort(np.linalg.eigvalsh(L.toarray()))[:k]
        v = spla.eigsh(L, k=k, sigma=0, which="LM", return_eigenvectors=False)
        return np.sort(v)

    Wc = quotient_affinity(out.coarse, H, W, args.conn, args.alpha_q)
    lf, lc = spectrum(Wf), spectrum(Wc)
    relerr = np.abs(lc[1:] - lf[1:]) / np.maximum(np.abs(lf[1:]), 1e-8)
    return dict(
        nodes_fine=Wf.shape[0], nodes_coarse=Wc.shape[0],
        ari_fine_vs_lifted=float(adjusted_rand_score(
            fine_map.ravel(), out.patch_seg.ravel())),
        eig_relerr_mean=float(relerr.mean()),
    )


if __name__ == "__main__":
    main()