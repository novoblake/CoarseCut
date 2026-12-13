"""Spectral-preservation analysis, CoarseCut R=3 (rounds-driven, as Table II R=3 row).
Run from repo root: python spectral_preservation.py --voc-root <dir>"""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import adjusted_rand_score
from coarsecut.coarsen import tascs_coarsen, _from_labels
from coarsecut.ncut import quotient_affinity, recursive_ncut, lift_labels
from coarsecut.pipeline import Dinov2Features
from torchvision.datasets import VOCSegmentation

def spectrum(Wm, k=8):  # copied from smoke_test.py (module has a bad docstring escape)
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    d = np.maximum(np.asarray(Wm.sum(axis=1)).ravel(), 1e-12)
    L = sp.identity(Wm.shape[0]) - sp.diags(1.0 / np.sqrt(d)) @ Wm @ sp.diags(1.0 / np.sqrt(d))
    if Wm.shape[0] <= 700:
        return np.sort(np.linalg.eigvalsh(L.toarray()))[:k]
    return np.sort(spla.eigsh(L, k=k, sigma=0, which="LM", return_eigenvectors=False))

ap = argparse.ArgumentParser()
ap.add_argument("--voc-root", required=True); ap.add_argument("--limit", type=int, default=50)
ap.add_argument("--out", default="results/spectral_preservation/ari_per_image.json")
a = ap.parse_args()
ext = Dinov2Features("dinov2_vitb14", 896, "cuda"); H, W = ext.hw; N = H * W
ds = VOCSegmentation(a.voc_root, year="2012", image_set="val", download=False)
rec = []
for k in range(a.limit):
    img, _ = ds[k]; feats = ext(np.asarray(img.convert("RGB")))
    fine = _from_labels(feats, np.arange(N), H, W)
    Wf = quotient_affinity(fine, H, W, 8, 6.0)
    mf = lift_labels(fine, recursive_ncut(Wf, tau=0.35, max_segments=30, mass=fine.mass), H, W)
    res = tascs_coarsen(feats, H, W, 8, rounds=3, target_ratio=0.0)
    Wc = quotient_affinity(res, H, W, 8, 6.0)
    mc = lift_labels(res, recursive_ncut(Wc, tau=0.35, max_segments=30, mass=res.mass), H, W)
    lf, lc = spectrum(Wf), spectrum(Wc)
    rel = np.abs(lc[1:] - lf[1:]) / np.maximum(np.abs(lf[1:]), 1e-12)
    rec.append(dict(image=k, nodes=int(res.num_nodes),
                    ari=float(adjusted_rand_score(mf.ravel(), mc.ravel())),
                    eig_rel_err=float(rel.mean()), eig_abs_err=float(np.abs(lc[1:]-lf[1:]).mean())))
    print(k, rec[-1], flush=True)
ari = np.array([r["ari"] for r in rec]); rel = np.array([r["eig_rel_err"] for r in rec])
hist, _ = np.histogram(ari, bins=np.round(np.arange(0, 0.91, 0.1), 1))
summ = dict(median_ari=float(np.median(ari)), pct_ari_gt_0_5=float((ari > 0.5).mean() * 100),
            n_gt_0_5=int((ari > 0.5).sum()), mean_eig_rel_err=float(rel.mean()),
            median_eig_rel_err=float(np.median(rel)), hist_0_to_0p8_bins_of_0p1=hist.tolist(),
            n_below_0=int((ari < 0).sum()), n_ge_0p8=int((ari >= 0.8).sum()))
json.dump(dict(config=dict(rounds=3, target_ratio=0.0, alpha_q=6.0, tau=0.35, max_segments=30,
      model="dinov2_vitb14", input=896, images=a.limit, eig_rel_err="mean_{k=1..7}|lc-lf|/lf (lambda_0 excluded)"),
      summary=summ, per_image=rec), open(a.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
