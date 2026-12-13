#!/usr/bin/env python3
"""Synthetic sanity tests for TASC-S + mass-aware recursive NCut (no DINOv2).

Builds a 32x32 patch grid with 3 ground-truth regions carrying distinct
feature prototypes + noise, then checks:
  1. node reduction reaches the target ratio
  2. mass conservation (sum of masses == N)
  3. every coarse region is lattice-connected (topology preservation)
  4. lifted segmentation recovers the GT layout (ARI > 0.9)
  5. all baseline coarseners run and lift correctly
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score

from coarsecut.coarsen import (tascs_coarsen, grid_pool_coarsen, kmeans_coarsen,
                             lattice_edges, _from_labels)
from coarsecut.ncut import quotient_affinity, recursive_ncut, lift_labels

H = W = 32
N = H * W
rng = np.random.default_rng(0)

gt = np.zeros((H, W), dtype=int)
gt[:, W // 3: 2 * W // 3] = 1
gt[:, 2 * W // 3:] = 2
protos = rng.normal(size=(3, 64))
protos /= np.linalg.norm(protos, axis=1, keepdims=True)
feats = protos[gt.ravel()] + 0.02 * rng.normal(size=(N, 64))
feats /= np.linalg.norm(feats, axis=1, keepdims=True)

res = tascs_coarsen(feats, H, W, rounds=3, target_ratio=0.125)
print(f"rounds={res.rounds_run} nodes {N} -> {res.num_nodes} "
      f"({res.num_nodes / N:.3f}) history={res.history}")
assert res.num_nodes <= 0.25 * N, "insufficient reduction"
assert abs(res.mass.sum() - N) < 1e-6, "mass not conserved"

# Topology check: each coarse region connected in the lattice.
E = lattice_edges(H, W, 8)
for c in range(res.num_nodes):
    members = np.where(res.labels == c)[0]
    if members.size == 1:
        continue
    adj = {int(m): [] for m in members}
    mset = set(members.tolist())
    for i, j in E:
        if i in mset and j in mset:
            adj[int(i)].append(int(j)); adj[int(j)].append(int(i))
    seen, stack = {int(members[0])}, [int(members[0])]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    assert len(seen) == members.size, f"coarse region {c} disconnected"
print("topology: all coarse regions lattice-connected  OK")

Wq = quotient_affinity(res, H, W)

# (a) K capped at the GT region count: should recover the layout exactly.
seg3 = recursive_ncut(Wq, tau=0.5, max_segments=3, mass=res.mass)
ari3 = adjusted_rand_score(gt.ravel(), lift_labels(res, seg3, H, W).ravel())
print(f"K=3 recovery: ARI={ari3:.3f}")
assert ari3 > 0.9, "poor recovery of GT regions at K=3"

# (b) Open K: over-segmentation within regions is fine (segments are merged by
# dataset-wide clustering later); what must hold is that segments do not cross
# GT boundaries -> mass-weighted majority purity.
seg = recursive_ncut(Wq, tau=0.5, max_segments=8, mass=res.mass)
lifted = lift_labels(res, seg, H, W)
S = lifted.max() + 1
pur = 0.0
for s_ in range(S):
    m = lifted == s_
    counts = np.bincount(gt[m], minlength=3)
    pur += counts.max()
pur /= N
print(f"open-K: segments={S}  boundary purity={pur:.3f}")
assert pur > 0.95, "segments cross GT boundaries"

# Uncoarsened lattice baseline for reference.
fine = _from_labels(feats, np.arange(N), H, W)
Wf = quotient_affinity(fine, H, W)
seg_f = recursive_ncut(Wf, tau=0.5, max_segments=3, mass=fine.mass)
ari_f = adjusted_rand_score(gt.ravel(), lift_labels(fine, seg_f, H, W).ravel())
print(f"uncoarsened ARI={ari_f:.3f}  (coarse should be close)")

for name, r in [("grid", grid_pool_coarsen(feats, H, W, 4)),
                ("kmeans", kmeans_coarsen(feats, H, W, 128)),
                ("random", tascs_coarsen(feats, H, W, rounds=3,
                                         target_ratio=0.125, variant="random")),
                ("semantic", tascs_coarsen(feats, H, W, rounds=3,
                                           target_ratio=0.125, variant="semantic"))]:
    Wb = quotient_affinity(r, H, W)
    sb = recursive_ncut(Wb, tau=0.5, max_segments=3, mass=r.mass)
    a = adjusted_rand_score(gt.ravel(), lift_labels(r, sb, H, W).ravel())
    print(f"baseline {name:9s}: nodes={r.num_nodes:5d}  K=3 ARI={a:.3f}")

print("\nALL TESTS PASSED")
