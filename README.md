# CoarseCut: Graph Coarsening Operators for Efficient Training-Free Semantic Segmentation at the Edge

**Ishan Narayan, Shashi Poddar** · CSIR–Central Scientific Instruments Organisation (CSIO), Chandigarh · Academy of Scientific and Innovative Research (AcSIR)

IEEE ICEdge 2026 (2nd International Conference on Intelligent Computing and Systems at the Edge), IISc Bengaluru · Paper #356

> **Coarsen before you cut.** Training-free segmentation turns frozen DINOv2 patches into a graph and partitions it with recursive normalized cuts. With one vertex per patch, the eigensolves dominate runtime (81% on a Jetson Orin Nano). CoarseCut first merges lattice-adjacent patches that look alike, keeping 14–21% of the vertices. Eigensolve time falls by 51% and mIoU stays within noise of the full graph. Nothing is trained.

![CoarseCut pipeline](assets/fig_pipeline.png)

## Highlights

- **Seven coarsening operators, one protocol.** Random, grid pooling, feature k-means, SLIC, semantic-only, TASC and TASC-S. All use the same DINOv2 features, the same recursive NCut and the same evaluation. Only the coarsening step changes.
- **CoarseCut (TASC-S).** A contraction score combining feature affinity, neighbourhood agreement and degree stability. Parallel non-conflicting matching. Volume-preserving self-loops for the cut. A proof that every coarse region is a connected image region.
- **A training-free knob.** The number of contraction rounds R trades accuracy against latency or energy at run time.
- **On-device numbers.** On a Jetson Orin Nano (15 W mode): about 1 s per image, 6.5 J per image, 66 MB of memory.

## Results

PASCAL VOC 2012 val (1,449 images), unsupervised protocol (K = 200 over-clustering, majority assignment, 21 classes).

### Coarsening operators

![Operators](assets/fig_operators.png)

| Operator | Connected regions | mIoU | Nodes | Coarsening time (s) |
| --- | :---: | ---: | ---: | ---: |
| Random | ✓ | 48.6 | 645 | 0.13 |
| Grid pooling | ✓ | 48.4 | 484 | 0.10 |
| Semantic-only | ✓ | 50.1 | 746 | 0.13 |
| TASC (γ = 0) | ✓ | 49.6 | 784 | 0.13 |
| SLIC | ✗ | 51.8 | 399 | 0.20 |
| k-means | ✗ | **53.0** | 512 | 8.75 |
| **CoarseCut (TASC-S)** | ✓ | 50.7 | 843 | 0.13 |

k-means is the most accurate but 43× slower than SLIC. SLIC gives the best accuracy per second. CoarseCut is the most accurate operator whose coarse regions are connected by construction.

### Contraction depth

![Depth sweep](assets/fig_depth_sweep.png)

| Config | Vertices kept | mIoU | Eigensolve (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Uncoarsened | 4,096 (100%) | 49.3 | 3.37 | – |
| R = 1 | 2,297 (56%) | 49.0 | 2.69 | 3.58 |
| R = 2 | 1,350 (33%) | 47.9 | 2.18 | 3.23 |
| R = 3 | 843 (21%) | 51.0 | 1.87 | 2.99 |
| R = 4 | 567 (14%) | 51.2 | 1.64 | 2.84 |

Desktop RTX A4000, median per image. Re-running only the evaluation's k-means with five seeds moves mIoU by about ±2 points, so these differences are within noise. Read the table as "no accuracy cost at 14–21% of the vertices", not as an accuracy gain.

### On device (CoarseCut, R = 3)

| Device | Backbone | Latency (s) | Avg power (W) | Energy (J/image) | Eigensolve share |
| --- | --- | ---: | ---: | ---: | ---: |
| Desktop RTX A4000 | ViT-B/14, 896 px | 3.55 | 36.2 (GPU) | 125 | 52% |
| Jetson Orin Nano, 15 W | ViT-S/14, 448 px | 1.03 | 6.5 (board) | 6.5 | 81% |

Measurement setup: medians over 30 VOC images after 20 warm-up runs, fp16, no TensorRT. Backbones and power rails differ, so the two rows are not a head-to-head comparison.

![Qualitative results](assets/fig_qualitative.jpg)

## Repository layout

```
coarsecut/coarsen.py       TASC-S contraction + baseline coarseners (random, semantic, grid, k-means, SLIC)
coarsecut/ncut.py          quotient affinity with volume self-loops, lowest-cost-first recursive NCut, exact lifting
coarsecut/pipeline.py      DINOv2 features -> coarsen -> NCut -> lift, with per-stage timing
eval_voc.py                VOC 2012 val evaluation (unsupervised protocol)
benchmark_edge.py          latency / memory / power / energy (tegrastats on Jetson, RAPL on x86, nvidia-smi)
spectral_preservation.py   ARI and eigenvalue agreement between full and coarse partitions
oracle_miou.py             oracle mIoU (majority ground-truth label per segment)
make_qualitative.py        qualitative figure
test_synthetic.py          correctness tests, no GPU or dataset needed
results/                   result files behind the paper's tables
assets/                    figures used in this README and on the poster
```

## Install

```bash
git clone https://github.com/novoblake/CoarseCut.git
cd CoarseCut
pip install -r requirements.txt
python test_synthetic.py          # should end with: ALL TESTS PASSED
```

DINOv2 weights are fetched with `torch.hub` on first use. `eval_voc.py` downloads PASCAL VOC 2012 (about 2 GB) into `--voc-root` if it is not there.

## Reproduce

```bash
# Operating-point sweep (R = 0 is the uncoarsened lattice)
for R in 0 1 2 3 4; do
  M=$([ $R -eq 0 ] && echo none || echo tascs)
  python eval_voc.py --voc-root ./data --method $M --rounds $R --target-ratio 0 --out runs/tascs_r$R
done

# Operator comparison (12.5% node budget)
for M in random semantic tasc tascs grid kmeans slic; do
  python eval_voc.py --voc-root ./data --method $M --out runs/op_$M
done

# Spectral preservation (first 50 images, R = 3)
python spectral_preservation.py --voc-root ./data

# Edge benchmark (Jetson: sudo nvpmodel -m <mode> && sudo jetson_clocks first)
python benchmark_edge.py --images voc_subset --tag desktop_a4000 --device cuda
python benchmark_edge.py --images voc_subset --tag nano_15w --device cuda --model dinov2_vits14 --input-size 448
```

Default hyperparameters (all runs): α = 4, κ = 2, γ = 1, θ = 0.15, α_q = 6, τ = 0.35, at most 30 segments, K = 200.

## Use on your own image

```python
import numpy as np
from skimage.io import imread
from coarsecut.pipeline import Dinov2Features, run_coarsecut

ext = Dinov2Features("dinov2_vitb14", 896, "cuda")
img = imread("example.jpg")[..., :3]
out = run_coarsecut(img, ext, method="tascs", rounds=3)
```

## Citation

```bibtex
@inproceedings{narayan2026coarsecut,
  title     = {Graph Coarsening Operators for Efficient Training-Free Semantic Segmentation at the Edge},
  author    = {Narayan, Ishan and Poddar, Shashi},
  booktitle = {Proceedings of the IEEE International Conference on Intelligent Computing and Systems at the Edge (ICEdge)},
  year      = {2026}
}
```

## Acknowledgements

DINOv2 (Meta AI) for the frozen features, and the normalized-cut line of work (Shi and Malik; TokenCut; DiffCut) that this builds on.

## License

MIT, see [LICENSE](LICENSE).
