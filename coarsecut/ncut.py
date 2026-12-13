"""
Mass-aware recursive normalized cut on the coarsened quotient graph.

Key correctness point vs. naive coarse NCut: intra-node affinity accumulated
during contraction (CoarsenResult.internal) is added as self-loops, so node
volumes on the quotient graph track fine-graph volumes. Without this, a coarse
node holding 40 patches and one holding 2 contribute equally to the NCut
normalization and large homogeneous regions get cut arbitrarily.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .coarsen import CoarsenResult, _quotient_edges, _semantic_affinity, lattice_edges


# ----------------------------------------------------------------------------
# Graph assembly
# ----------------------------------------------------------------------------

def quotient_affinity(res: CoarsenResult, H: int, W: int, conn: int = 8,
                      alpha_q: float = 6.0) -> sp.csr_matrix:
    """Sparse symmetric affinity of the coarsened graph with volume self-loops."""
    E_lat = lattice_edges(H, W, conn)
    E = _quotient_edges(res.labels, E_lat)
    n = res.num_nodes
    if E.size == 0:
        return sp.identity(n, format="csr")
    w = _semantic_affinity(res.feats, E, alpha_q)
    rows = np.concatenate([E[:, 0], E[:, 1], np.arange(n)])
    cols = np.concatenate([E[:, 1], E[:, 0], np.arange(n)])
    vals = np.concatenate([w, w, res.internal])
    W_ = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return W_


# ----------------------------------------------------------------------------
# Fiedler vector
# ----------------------------------------------------------------------------

def _fiedler(Wsub: sp.csr_matrix) -> np.ndarray:
    """Second eigenvector of L_sym = I - D^-1/2 W D^-1/2."""
    n = Wsub.shape[0]
    Wsub = Wsub.tocsr(copy=True)
    Wsub.eliminate_zeros()      # stored zeros would count as edges below
    d = np.asarray(Wsub.sum(axis=1)).ravel()
    d = np.maximum(d, 1e-12)
    Dm12 = sp.diags(1.0 / np.sqrt(d))
    Lsym = sp.identity(n) - Dm12 @ Wsub @ Dm12

    # Disconnected subgraphs make L singular: shift-invert fails ("factor is
    # exactly singular") and ARPACK may not converge. When the subgraph splits,
    # the smallest component IS the optimal cut (NCut = 0), so return an
    # indicator of it directly instead of solving an eigenproblem.
    ncomp, comp = sp.csgraph.connected_components(Wsub, directed=False)
    if ncomp > 1:
        sizes = np.bincount(comp)
        return (comp == np.argmin(sizes)).astype(float)

    if n <= 512:
        vals, vecs = np.linalg.eigh(Lsym.toarray())
        v = vecs[:, 1]
    else:
        v = None
        for attempt in ("shift_invert", "lobpcg", "dense"):
            try:
                if attempt == "shift_invert":
                    vals, vecs = spla.eigsh(Lsym, k=2, sigma=-1e-6, which="LM")
                    v = vecs[:, np.argsort(vals)[1]]
                elif attempt == "lobpcg":
                    X = np.random.default_rng(0).normal(size=(n, 2))
                    X[:, 0] = np.sqrt(d)                    # known null vector
                    vals, vecs = spla.lobpcg(Lsym, X, largest=False,
                                             maxiter=200, tol=1e-6)
                    v = vecs[:, np.argsort(vals)[1]]
                else:
                    vals, vecs = np.linalg.eigh(Lsym.toarray())
                    v = vecs[:, 1]
                if np.all(np.isfinite(v)):
                    break
            except Exception:
                continue
        if v is None:
            v = np.random.default_rng(0).normal(size=n)   # never crash a run
    # Back to the random-walk indicator (Shi-Malik): z = D^-1/2 v.
    return v / np.sqrt(d)


# ----------------------------------------------------------------------------
# NCut cost and threshold search
# ----------------------------------------------------------------------------

def _ncut_cost(Wsub: sp.csr_matrix, mask_a: np.ndarray) -> float:
    d = np.asarray(Wsub.sum(axis=1)).ravel()
    assoc_a = d[mask_a].sum()
    assoc_b = d[~mask_a].sum()
    if assoc_a <= 0 or assoc_b <= 0:
        return np.inf
    # cut(A,B) = assoc(A) - links(A,A)
    Wa = Wsub[mask_a][:, mask_a]
    cut = assoc_a - Wa.sum()
    return float(cut / assoc_a + cut / assoc_b)


def _best_bipartition(Wsub: sp.csr_matrix, n_thresh: int = 32):
    z = _fiedler(Wsub)
    qs = np.quantile(z, np.linspace(0.05, 0.95, n_thresh))
    best_cost, best_mask = np.inf, None
    for t in np.unique(qs):
        mask = z > t
        if mask.all() or (~mask).all():
            continue
        c = _ncut_cost(Wsub, mask)
        if c < best_cost:
            best_cost, best_mask = c, mask
    return best_cost, best_mask


# ----------------------------------------------------------------------------
# Recursive partitioning
# ----------------------------------------------------------------------------

def recursive_ncut(W_: sp.csr_matrix,
                   tau: float = 0.35,
                   min_size: int = 3,
                   max_segments: int = 30,
                   mass: np.ndarray | None = None,
                   min_mass: float = 0.0) -> np.ndarray:
    """Partition the graph; returns (n,) segment labels on coarse nodes.

    Splitting continues while the best NCut cost is below tau, both sides meet
    the minimum size (in nodes and, optionally, in original-patch mass), and
    fewer than max_segments exist.
    """
    import heapq
    n = W_.shape[0]
    labels = np.zeros(n, dtype=np.int64)
    mass = mass if mass is not None else np.ones(n)

    def evaluate(idx):
        """Best admissible split of a leaf, or None."""
        if idx.size < 2 * min_size:
            return None
        Wsub = W_[idx][:, idx].tocsr()
        cost, mask = _best_bipartition(Wsub)
        if mask is None or cost > tau:
            return None
        a, b = idx[mask], idx[~mask]
        if (a.size < min_size or b.size < min_size or
                mass[a].sum() < min_mass or mass[b].sum() < min_mass):
            return None
        return cost, a, b

    heap, counter = [], 0
    first = evaluate(np.arange(n))
    if first is not None:
        heapq.heappush(heap, (first[0], counter, first[1], first[2]))
        counter += 1

    next_label = 1
    # Globally greedy: always apply the lowest-NCut-cost split available, so a
    # segment cap is never spent on a cheap internal split while a genuine
    # component boundary waits (order-robust, unlike LIFO recursion).
    while heap and next_label < max_segments:
        _, _, a, b = heapq.heappop(heap)
        labels[b] = next_label
        next_label += 1
        for child in (a, b):
            ev = evaluate(child)
            if ev is not None:
                heapq.heappush(heap, (ev[0], counter, ev[1], ev[2]))
                counter += 1
    _, labels = np.unique(labels, return_inverse=True)
    return labels


# ----------------------------------------------------------------------------
# Label lifting
# ----------------------------------------------------------------------------

def lift_labels(res: CoarsenResult, coarse_seg: np.ndarray,
                H: int, W: int) -> np.ndarray:
    """Exact lifting: every patch inherits its coarse node's segment label."""
    return coarse_seg[res.labels].reshape(H, W)
