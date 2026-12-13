# Result files

| Folder | Contents | Paper table |
| --- | --- | --- |
| `voc_operating_points/` | `eval_voc.py` output for the uncoarsened graph and R = 1–4 (VOC 2012 val, 1,449 images): mIoU, pixel accuracy, median nodes, per-stage median times, full config | Operating-point sweep, per-stage timing |
| `edge/` | `benchmark_edge.py` output on the desktop RTX A4000 (30 images after 20 warm-ups): per-image CSV and summary | Device table, desktop row |
| `spectral_preservation/` | Per-image ARI between full-graph and coarse-graph partitions, first 50 images, R = 3 | Spectral-preservation analysis |

`mIoU` is the many-to-one majority assignment used in the paper; `mIoU_hungarian` (one-to-one matching) is reported for reference only.
Note: the desktop summary's `tag` field reads `desktop_a6000`, while the paper reports an RTX A4000. [CONFIRM the GPU and correct either the tag or the text before publishing.]
