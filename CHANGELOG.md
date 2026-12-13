# Changelog

## v1.0.1
- `coarsecut/ncut.py`, `_fiedler`: drop explicitly stored zero weights before the
  connected-components check. Zero affinities (max(0, cos)^alpha with a negative cosine)
  were counted as edges, so a disconnected subgraph was treated as connected and sent to
  the eigensolver, which then returned a degenerate split. `test_synthetic.py` fails
  without this fix and passes with it.

## v1.0.0
- Code as used for the ICEdge 2026 camera-ready results (package renamed from the
  working name `topocut` to `coarsecut`; no other code changes).
