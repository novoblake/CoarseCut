"""
End-to-end CoarseCut pipeline: DINOv2 features -> TASC-S -> recursive NCut ->
lifted patch segmentation, with per-stage timing (feature / coarsen /
spectral / lift) for the efficiency tables.
"""

from __future__ import annotations

import time
import dataclasses
import numpy as np

from .coarsen import (tascs_coarsen, grid_pool_coarsen, kmeans_coarsen,
                      slic_coarsen, CoarsenResult, _from_labels)
from .ncut import quotient_affinity, recursive_ncut, lift_labels


# ----------------------------------------------------------------------------
# DINOv2 feature extractor
# ----------------------------------------------------------------------------

class Dinov2Features:
    """Frozen DINOv2 patch features on a regular grid.

    model_name: dinov2_vits14 | dinov2_vitb14 (default) | dinov2_vitl14
    input_size: resized so the grid is input_size/14 per side
                (896 -> 64x64, 448 -> 32x32).
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_name: str = "dinov2_vitb14",
                 input_size: int = 896, device: str = "cuda",
                 fp16: bool = True):
        import torch
        assert input_size % 14 == 0, "input_size must be a multiple of 14"
        self.torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.fp16 = fp16 and self.device == "cuda"
        self.input_size = input_size
        self.grid = input_size // 14
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        if self.fp16:
            self.model.half()

    @property
    def hw(self):
        return self.grid, self.grid

    def __call__(self, image_rgb_uint8: np.ndarray) -> np.ndarray:
        """image (H0, W0, 3) uint8 -> (grid*grid, C) float32 unit-norm."""
        torch = self.torch
        from skimage.transform import resize
        img = resize(image_rgb_uint8, (self.input_size, self.input_size),
                     preserve_range=True, anti_aliasing=True).astype(np.float32) / 255.0
        img = (img - self.MEAN) / self.STD
        x = torch.from_numpy(img).permute(2, 0, 1)[None].to(self.device)
        if self.fp16:
            x = x.half()
        with torch.no_grad():
            out = self.model.forward_features(x)
        f = out["x_norm_patchtokens"][0].float().cpu().numpy()
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        return f


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class CoarseCutOutput:
    patch_seg: np.ndarray        # (H, W) int segment map on the patch grid
    coarse: CoarsenResult
    n_segments: int
    timings: dict                # seconds per stage
    seg_feats: np.ndarray        # (S, C) mean DINOv2 feature per segment


def _sync(dev):
    try:
        import torch
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def run_coarsecut(
    image_rgb: np.ndarray,
    extractor: Dinov2Features,
    method: str = "tascs",              # tascs|tasc|semantic|random|grid|kmeans|slic|none
    conn: int = 8,
    alpha: float = 4.0, kappa: float = 2.0, gamma: float = 1.0,
    threshold: float = 0.15, rounds: int = 3, target_ratio: float = 0.125,
    alpha_q: float = 6.0, tau: float = 0.35,
    min_size: int = 3, max_segments: int = 30,
    seed: int = 0,
) -> CoarseCutOutput:
    H, W = extractor.hw
    t = {}

    t0 = time.perf_counter(); _sync(extractor.device)
    feats = extractor(image_rgb)
    _sync(extractor.device); t["feature"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if method in ("tascs", "tasc", "semantic", "random"):
        res = tascs_coarsen(feats, H, W, conn, alpha, kappa, gamma,
                            threshold, rounds, target_ratio, variant=method,
                            rng=np.random.default_rng(seed))
    elif method == "grid":
        # Match the node budget of R rounds of pairwise contraction (2^R).
        factor = int(round((1.0 / max(target_ratio, 1e-6)) ** 0.5))
        res = grid_pool_coarsen(feats, H, W, factor=max(factor, 2))
    elif method == "kmeans":
        res = kmeans_coarsen(feats, H, W,
                             n_clusters=max(int(target_ratio * H * W), 8), seed=seed)
    elif method == "slic":
        res = slic_coarsen(image_rgb, feats, H, W,
                           n_segments=max(int(target_ratio * H * W), 8))
    elif method == "none":
        res = _from_labels(feats, np.arange(H * W), H, W)   # uncoarsened lattice
    else:
        raise ValueError(method)
    t["coarsen"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    W_ = quotient_affinity(res, H, W, conn, alpha_q)
    seg = recursive_ncut(W_, tau=tau, min_size=min_size,
                         max_segments=max_segments, mass=res.mass)
    t["spectral"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    patch_seg = lift_labels(res, seg, H, W)
    t["lift"] = time.perf_counter() - t0
    t["total"] = sum(t.values())

    S = int(patch_seg.max()) + 1
    seg_feats = np.zeros((S, feats.shape[1]))
    cnt = np.zeros(S)
    np.add.at(seg_feats, patch_seg.ravel(), feats)
    np.add.at(cnt, patch_seg.ravel(), 1.0)
    seg_feats /= np.maximum(cnt[:, None], 1e-12)
    seg_feats /= np.maximum(np.linalg.norm(seg_feats, axis=1, keepdims=True), 1e-12)

    return CoarseCutOutput(patch_seg, res, S, t, seg_feats)
