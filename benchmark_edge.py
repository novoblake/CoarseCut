#!/usr/bin/env python3
"""
Cross-device latency / memory / power / energy benchmark for CoarseCut.

Runs the full pipeline over a folder of images with warmup, then reports
median and p95 latency (per stage and end-to-end), throughput, peak memory,
average power, and energy per image (J/img).

Power backends (auto-detected, or forced with --power):
  tegrastats : Jetson (parses VDD_IN / POM_5V_IN total board power)
  rapl       : x86 CPU package energy via /sys/class/powercap (NUC, UP board)
  none       : latency/memory only (e.g., if using an external meter)

Protocol used in the paper: identical PyTorch + SciPy stack on every device,
fp16 on CUDA devices, no TensorRT/ONNX. Lock clocks first on Jetson:
  sudo nvpmodel -m <mode> && sudo jetson_clocks
Record JetPack/CUDA versions and power mode with --tag.

Usage:
  python benchmark_edge.py --images ./voc_subset --device cuda --tag orin_maxn
  python benchmark_edge.py --images ./voc_subset --device cpu  --tag nuc_cpu \
      --model dinov2_vits14 --input-size 448
"""

from __future__ import annotations

import argparse, csv, glob, json, os, re, subprocess, threading, time
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coarsecut.pipeline import Dinov2Features, run_coarsecut


# ----------------------------------------------------------------------------
# Power sampling backends
# ----------------------------------------------------------------------------

class PowerSampler:
    def __init__(self, backend: str, interval_ms: int = 100):
        self.backend, self.interval = backend, interval_ms / 1000.0
        self.samples, self._stop = [], threading.Event()
        self._proc, self._thread = None, None
        self._rapl_files = []
        if backend == "rapl":
            self._rapl_files = sorted(glob.glob(
                "/sys/class/powercap/intel-rapl:*/energy_uj"))
            if not self._rapl_files:
                raise RuntimeError("RAPL not available; try --power none")

    @staticmethod
    def autodetect() -> str:
        if os.path.exists("/usr/bin/tegrastats") or os.path.exists("/sys/devices/soc0"):
            return "tegrastats"
        if glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj"):
            return "rapl"
        # desktop/workstation NVIDIA GPU (incl. Windows): nvidia-smi
        try:
            import shutil
            if shutil.which("nvidia-smi"):
                return "nvidia_smi"
        except Exception:
            pass
        return "none"

    # -- tegrastats: parse "VDD_IN 5346mW/5346mW" or "POM_5V_IN 4520/4520" ----
    _TEGRA_RE = re.compile(r"(VDD_IN|POM_5V_IN)\s+(\d+)(?:mW)?/")

    def start(self):
        if self.backend == "tegrastats":
            self._proc = subprocess.Popen(
                ["tegrastats", "--interval", str(int(self.interval * 1000))],
                stdout=subprocess.PIPE, text=True)
            self._thread = threading.Thread(target=self._read_tegra, daemon=True)
            self._thread.start()
        elif self.backend == "rapl":
            self._thread = threading.Thread(target=self._read_rapl, daemon=True)
            self._thread.start()
        elif self.backend == "nvidia_smi":
            self._thread = threading.Thread(target=self._read_nvsmi, daemon=True)
            self._thread.start()

    def _read_tegra(self):
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            m = self._TEGRA_RE.search(line)
            if m:
                self.samples.append((time.perf_counter(), float(m.group(2)) / 1000.0))

    def _read_nvsmi(self):
        """Poll instantaneous GPU power (W) via nvidia-smi. Works on Windows
        and Linux; samples power.draw at the configured interval."""
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi",
                     "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    text=True).strip().splitlines()
                w = float(out[0])                      # first GPU
                self.samples.append((time.perf_counter(), w))
            except Exception:
                pass
            time.sleep(self.interval)

    def _read_rapl(self):
        def read():
            return sum(int(open(f).read()) for f in self._rapl_files) / 1e6  # J
        last_e, last_t = read(), time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.interval)
            e, t = read(), time.perf_counter()
            de = e - last_e
            if de < 0:  # counter wrap
                last_e, last_t = e, t
                continue
            self.samples.append((t, de / (t - last_t)))
            last_e, last_t = e, t

    def stop(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
        if self._thread:
            self._thread.join(timeout=2)

    def mean_power_between(self, t0: float, t1: float) -> float:
        p = [w for (t, w) in self.samples if t0 <= t <= t1]
        return float(np.mean(p)) if p else float("nan")


def peak_memory_mb(device: str) -> float:
    try:
        import torch
        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of jpg/png test images")
    ap.add_argument("--tag", required=True,
                    help="platform tag, e.g. orin_maxn / orin_30w / nano_15w / nuc_cpu")
    ap.add_argument("--out", default="bench")
    ap.add_argument("--method", default="tascs")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--target-ratio", type=float, default=0.125)
    ap.add_argument("--model", default="dinov2_vitb14")
    ap.add_argument("--input-size", type=int, default=896)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--power", default="auto",
                    choices=["auto", "tegrastats", "rapl", "nvidia_smi", "none"])
    args = ap.parse_args()

    files = sorted(sum([glob.glob(os.path.join(args.images, e))
                        for e in ("*.jpg", "*.jpeg", "*.png")], []))
    assert files, f"no images in {args.images}"
    from skimage.io import imread
    imgs = [imread(f) for f in files[: args.warmup + args.n]]
    imgs = [(i if i.ndim == 3 else np.stack([i] * 3, -1))[..., :3] for i in imgs]

    ext = Dinov2Features(args.model, args.input_size, args.device)

    backend = PowerSampler.autodetect() if args.power == "auto" else args.power
    sampler = PowerSampler(backend) if backend != "none" else None
    print(f"[bench] tag={args.tag} device={args.device} power={backend} "
          f"model={args.model}@{args.input_size}")

    if sampler:
        sampler.start()
        time.sleep(1.0)

    rows = []
    try:
        import torch
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    for k, img in enumerate(imgs):
        t0 = time.perf_counter()
        out = run_coarsecut(img, ext, method=args.method, rounds=args.rounds,
                          target_ratio=args.target_ratio)
        t1 = time.perf_counter()
        if k < args.warmup:
            continue
        row = dict(image=k, wall=t1 - t0, nodes=out.coarse.num_nodes,
                   segments=out.n_segments, **out.timings)
        if sampler:
            row["power_w"] = sampler.mean_power_between(t0, t1)
            row["energy_j"] = row["power_w"] * row["wall"]
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"  [{k + 1 - args.warmup}/{args.n}] {row['wall']:.3f}s", flush=True)

    if sampler:
        sampler.stop()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def stat(key):
        v = np.array([r[key] for r in rows if not np.isnan(r.get(key, np.nan))])
        return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) \
            if v.size else dict(median=float("nan"), p95=float("nan"))

    summary = dict(
        tag=args.tag, device=args.device, model=args.model,
        input_size=args.input_size, method=args.method, rounds=args.rounds,
        n=len(rows), power_backend=backend,
        latency_s=stat("wall"),
        stage_median_s={k: float(np.median([r[k] for r in rows]))
                        for k in ("feature", "coarsen", "spectral", "lift")},
        spectral_fraction=float(np.median([r["spectral"] / r["wall"] for r in rows])),
        throughput_img_s=float(1.0 / np.median([r["wall"] for r in rows])),
        peak_mem_mb=peak_memory_mb(args.device),
        power_w=stat("power_w") if sampler else None,
        energy_j_per_img=stat("energy_j") if sampler else None,
    )
    with open(os.path.join(args.out, f"{args.tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()