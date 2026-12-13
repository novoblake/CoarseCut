"""
TASC-S: Topology-Aware Semantic Contraction with Stability.

Implements the CoarseCut coarsening stage plus all baseline coarseners used in
the paper (random contraction, semantic-only, grid pooling, feature k-means,
SLIC superpixels). Every coarsener returns the same CoarsenResult so the
downstream spectral stage is shared and comparisons are controlled.

All array code is NumPy; no learned parameters anywhere.
"""

from __future__ import annotations

import dataclasses
import numpy as np


# ----------------------------------------------------------------------------
# Lattice construction
# ----------------------------------------------------------------------------

def lattice_edges(H: int, W: int, conn: int = 8) -> np.ndarray:
    """Edge list (M,2) of the H x W image lattice, 4- or 8-connected.

    Node index of patch (r, c) is r * W + c. Each undirected edge appears once
    with i < j.
    """
    assert conn in (4, 8)
    idx = np.arange(H * W).reshape(H, W)
    edges = [
        np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1),   # right
        np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1),   # down
    ]
    if conn == 8:
        edges += [
            np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()], axis=1),  # dr
            np.stack([idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()], axis=1),  # dl
        ]
    E = np.concatenate(edges, axis=0)
    return np.ascontiguousarray(E, dtype=np.int64)


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class CoarsenResult:
    labels: np.ndarray      # (N,) patch -> coarse node id in [0, Nc)
    feats: np.ndarray       # (Nc, C) L2-normalized coarse features
    mass: np.ndarray        # (Nc,) number of original patches per coarse node
    internal: np.ndarray    # (Nc,) accumulated intra-node affinity (volume fix)
    rounds_run: int
    history: list           # per-round dicts: nodes, edges, contracted

    @property
    def num_nodes(self) -> int:
        return int(self.feats.shape[0])


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------

def _quotient_edges(labels: np.ndarray, E_lattice: np.ndarray) -> np.ndarray:
    """Unique coarse edges induced by the original lattice.

    Two coarse nodes are adjacent iff any of their constituent patches are
    lattice neighbours (topology preservation: the quotient is a minor of the
    planar lattice).
    """
    a = labels[E_lattice[:, 0]]
    b = labels[E_lattice[:, 1]]
    keep = a != b
    a, b = a[keep], b[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    packed = lo.astype(np.int64) * (labels.max() + 1) + hi
    _, first = np.unique(packed, return_index=True)
    return np.stack([lo[first], hi[first]], axis=1)


def _semantic_affinity(feats: np.ndarray, E: np.ndarray, alpha: float) -> np.ndarray:
    """s_ij = max(0, f_i . f_j) ** alpha  on unit-norm features."""
    dots = np.einsum("ec,ec->e", feats[E[:, 0]], feats[E[:, 1]])
    return np.maximum(dots, 0.0) ** alpha


def _node_stats(E: np.ndarray, s: np.ndarray, n: int):
    """Weighted degree d_i and local mean affinity mu_i from the edge list."""
    d = np.zeros(n)
    cnt = np.zeros(n)
    for col in (0, 1):
        np.add.at(d, E[:, col], s)
        np.add.at(cnt, E[:, col], 1.0)
    mu = d / np.maximum(cnt, 1.0)
    return d, mu


def _greedy_matching(E: np.ndarray, q: np.ndarray, n: int,
                     threshold: float) -> np.ndarray:
    """Maximal non-conflicting matching by descending contraction score.

    Each node participates in at most one contraction per round, which makes
    the round order-independent up to score ties and safely parallel.
    Returns (K, 2) matched pairs.
    """
    order = np.argsort(-q)
    used = np.zeros(n, dtype=bool)
    pairs = []
    for e in order:
        if q[e] < threshold:
            break
        i, j = E[e]
        if used[i] or used[j]:
            continue
        used[i] = used[j] = True
        pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _contract(labels, feats, mass, internal, pairs, pair_affinity):
    """Apply one parallel contraction round; returns compacted new state."""
    n = feats.shape[0]
    parent = np.arange(n)
    parent[pairs[:, 1]] = pairs[:, 0]          # j -> i (each node matched once)

    # Compact relabeling.
    reps = np.unique(parent)
    remap = np.full(n, -1, dtype=np.int64)
    remap[reps] = np.arange(reps.size)
    new_of_old = remap[parent]                 # old coarse id -> new coarse id

    nc = reps.size
    new_mass = np.zeros(nc)
    np.add.at(new_mass, new_of_old, mass)

    new_feats = np.zeros((nc, feats.shape[1]))
    np.add.at(new_feats, new_of_old, feats * mass[:, None])
    new_feats /= np.maximum(new_mass[:, None], 1e-12)
    # Re-normalize: mass-weighted means of unit vectors are not unit vectors,
    # and Eq. (1) assumes unit norm. Silent shrinkage otherwise.
    norms = np.linalg.norm(new_feats, axis=1, keepdims=True)
    new_feats /= np.maximum(norms, 1e-12)

    new_internal = np.zeros(nc)
    np.add.at(new_internal, new_of_old, internal)
    # The contracted edge's affinity becomes intra-node volume (x2: both
    # half-edges), so NCut volumes on the quotient track fine-graph volumes.
    np.add.at(new_internal, new_of_old[pairs[:, 0]], 2.0 * pair_affinity)

    new_labels = new_of_old[labels]
    return new_labels, new_feats, new_mass, new_internal


# ----------------------------------------------------------------------------
# TASC-S coarsening (the proposed method)
# ----------------------------------------------------------------------------

def tascs_coarsen(
    feats: np.ndarray,            # (N, C) unit-norm patch features
    H: int, W: int,
    conn: int = 8,
    alpha: float = 4.0,
    kappa: float = 2.0,
    gamma: float = 1.0,
    threshold: float = 0.15,
    rounds: int = 3,
    target_ratio: float | None = 0.125,
    eps: float = 1e-8,
    variant: str = "tascs",       # "tascs" | "tasc" (gamma=0) | "semantic" | "random"
    rng: np.random.Generator | None = None,
) -> CoarsenResult:
    """Run R rounds of topology-preserving parallel contraction."""
    N = H * W
    assert feats.shape[0] == N
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)

    E_lat = lattice_edges(H, W, conn)
    labels = np.arange(N)
    mass = np.ones(N)
    internal = np.zeros(N)
    history = []
    rng = rng or np.random.default_rng(0)

    r = 0
    for r in range(1, rounds + 1):
        E = _quotient_edges(labels, E_lat)
        if E.size == 0:
            r -= 1
            break
        s = _semantic_affinity(feats, E, alpha)

        if variant == "random":
            q = rng.random(s.shape)
            thr = -1.0
        elif variant == "semantic":
            q, thr = s, threshold
        else:
            d, mu = _node_stats(E, s, feats.shape[0])
            g = np.abs(mu[E[:, 0]] - mu[E[:, 1]])
            delta = np.abs(d[E[:, 0]] - d[E[:, 1]]) / (d[E[:, 0]] + d[E[:, 1]] + eps)
            if variant == "tasc":
                delta = np.zeros_like(delta)
            q = s * np.exp(-kappa * g - gamma * delta)
            thr = threshold

        pairs = _greedy_matching(E, q, feats.shape[0], thr)

        # Respect target node budget within the round.
        if target_ratio is not None:
            budget = feats.shape[0] - int(np.ceil(target_ratio * N))
            if budget <= 0:
                r -= 1
                break
            pairs = pairs[:budget]
        if pairs.shape[0] == 0:
            r -= 1
            break

        eid = {}
        packed = pairs[:, 0] * N + pairs[:, 1]
        Epacked = np.minimum(E[:, 0], E[:, 1]) * N + np.maximum(E[:, 0], E[:, 1])
        lut = dict(zip(Epacked.tolist(), s.tolist()))
        pair_aff = np.array([lut[p] for p in packed.tolist()])

        labels, feats, mass, internal = _contract(
            labels, feats, mass, internal, pairs, pair_aff)
        history.append(dict(round=r, nodes=int(feats.shape[0]),
                            edges=int(E.shape[0]), contracted=int(pairs.shape[0])))
        if target_ratio is not None and feats.shape[0] <= target_ratio * N:
            break

    return CoarsenResult(labels, feats, mass, internal, r, history)


# ----------------------------------------------------------------------------
# Baseline coarseners (Table: comparison with generic coarsening)
# ----------------------------------------------------------------------------

def grid_pool_coarsen(feats: np.ndarray, H: int, W: int,
                      factor: int = 2) -> CoarsenResult:
    """Regular grid pooling: factor x factor blocks become coarse nodes."""
    N = H * W
    rr, cc = np.divmod(np.arange(N), W)
    Wc = int(np.ceil(W / factor))
    labels = (rr // factor) * Wc + (cc // factor)
    _, labels = np.unique(labels, return_inverse=True)
    return _from_labels(feats, labels, H, W)


def kmeans_coarsen(feats: np.ndarray, H: int, W: int, n_clusters: int,
                   seed: int = 0) -> CoarsenResult:
    """Feature k-means: ignores topology; coarse nodes may be disconnected."""
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3)
    labels = km.fit_predict(feats.astype(np.float32))
    _, labels = np.unique(labels, return_inverse=True)
    return _from_labels(feats, labels, H, W)


def slic_coarsen(image_rgb: np.ndarray, feats: np.ndarray, H: int, W: int,
                 n_segments: int, compactness: float = 10.0) -> CoarsenResult:
    """SLIC superpixels on RGB, mapped to the patch grid.

    The classical 'reduce nodes before spectral clustering' baseline every
    reviewer will ask about. Superpixels are computed at image resolution and
    downsampled (majority) to the H x W patch grid.
    """
    from skimage.segmentation import slic
    from skimage.transform import resize
    sp = slic(image_rgb, n_segments=n_segments, compactness=compactness,
              start_label=0, channel_axis=-1)
    sp_small = resize(sp, (H, W), order=0, preserve_range=True,
                      anti_aliasing=False).astype(np.int64)
    _, labels = np.unique(sp_small.ravel(), return_inverse=True)
    return _from_labels(feats, labels, H, W)


def _from_labels(feats: np.ndarray, labels: np.ndarray, H: int, W: int
                 ) -> CoarsenResult:
    """Build a CoarsenResult from an arbitrary patch labelling."""
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    nc = int(labels.max()) + 1
    mass = np.zeros(nc)
    np.add.at(mass, labels, 1.0)
    F = np.zeros((nc, feats.shape[1]))
    np.add.at(F, labels, feats)
    F /= np.maximum(mass[:, None], 1e-12)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    return CoarsenResult(labels, F, mass, np.zeros(nc), 0, [])
