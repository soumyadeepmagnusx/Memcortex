# MemCortex

**CPU-Native Dual-Pathway Neuromorphic Continual Learning via Sparse Distributed Representations and Bit-Packed Episodic Memory**

[![CI](https://github.com/soumyadeepmagnusx/sourcortex/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/soumyadeepmagnusx/sourcortex/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-2563eb.svg)](https://www.python.org/downloads/)
[![Zero PyTorch/TF](https://img.shields.io/badge/framework-NumPy%20%2B%20Numba%20%40njit-0f766e.svg)](#30-second-quickstart)
[![Episodic Budget <= 64 KiB](https://img.shields.io/badge/episodic%20store-%E2%89%A4%2064%20KiB-b45309.svg)](#full-60k10k-split-mnist-10-seeds-09)
[![Resident Payload < 4.0 MB](https://img.shields.io/badge/total%20RAM-0.92%20MB%20%28%3C%204.0%20MB%29-0f766e.svg)](#total-resident-memory-vs-accuracy)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)

**MemCortex** is a production-grade Python 3.11+ continual-learning framework implemented purely in Python, NumPy, and Numba (`@njit`) for standard CPUs **with zero PyTorch or TensorFlow dependencies**. It resolves class-incremental catastrophic forgetting without storing raw training images, using `< 1 MB` of total resident arrays (`0.92 MB`) and a `<= 64 KiB` (`61.64 KiB`) bit-packed Kanerva/Hopfield episodic buffer.

See [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [docs/technical_report.pdf](docs/technical_report.pdf) for full mathematical derivations, the Wake–Sleep architecture diagram, and complete experimental analysis.

---

## 30-Second Quickstart

### Install

```bash
pip install git+https://github.com/soumyadeepmagnusx/sourcortex.git
```

For local development (including `ruff`, `mypy`, and `pytest` with strict `NumbaWarning` error gating):

```bash
git clone https://github.com/soumyadeepmagnusx/sourcortex.git
cd sourcortex
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Python API

```python
from memcortex import Config, MemCortex

cfg = Config.vision_28x28(n_classes=10, seed=42)
model = MemCortex.from_config(cfg)

# Train sequentially task-by-task without retaining raw images
model.fit_task(x_task0, y_task0, task_id=0)
model.fit_task(x_task1, y_task1, task_id=1)

# 100% stateless, task-agnostic evaluation & memory/op accounting
metrics = model.evaluate(x_test, y_test)
print(f"Accuracy: {metrics['accuracy_pct']:.2f}%")
print("Episodic KiB:", model.memory_summary()["kib_used"])
print("Total Resident MB:", metrics["resident_bytes"]["total_mb"])
print("Active Sparse Ops/img:", metrics["ops_per_image"]["total_synaptic_ops"])

# Pickle-free .npz checkpointing (allow_pickle=False) with full RNG state
model.save("memcortex_ckpt.npz")
restored = MemCortex.load("memcortex_ckpt.npz")
```

### CLI & Examples

```bash
python -m memcortex info
python -m memcortex info --json
python -m memcortex quickstart
python -m memcortex benchmark-quick
python -m memcortex benchmark-ablation

python examples/quickstart.py
python examples/checkpoint_and_eval.py
```

---

## Architecture Overview

MemCortex pairs a **sparse high-separability sensory encoder** with **two complementary memory pathways** (`KWTASparseEncoder`, `EpisodicMemoryStore`, and `MetaplasticConsolidator`):

1. **Contrast-Normalized $k$-WTA SDR Encoder (`encoder.py`)**:
   - Sparse CSR receptive fields mixing multi-scale 2D oriented Gabor edge filters (`5x5`, `7x7`, `9x9`), zero-mean random local patches, and global sparse projections (`100,999` active MACs per `28x28` image, `16.1x` fewer ops than dense projection).
   - `@njit`-accelerated L1-resident min-heap selects exact `k_active = 36` winners out of `2048` neurons (`1.76%` active spikes, `98.24%` silent) with strict NaN/Inf input validation.
2. **Fast Bit-Packed Kanerva/Hopfield Store (`memory.py`)**:
   - Preallocated fixed-size buffers strictly bounded to `<= 65,536` bytes (`240` prototypes × `32 uint64` words + metadata = `63,120 B` / `61.64 KiB`).
   - Surprise-gated writes merge redundant patterns and apply class-balanced eviction so every seen class retains equal quota (`24` prototypes/digit on 10-class MNIST) with stratified class-balanced wake-sleep replay.
3. **Metaplastic Slow Neocortical Readout (`plasticity.py`)**:
   - Sparse active-row three-factor Hebbian/STDP updates modulated by prediction-surprise neuromodulation (`neuromod_gain`) and per-synapse metaplastic anchors ($\Omega_{rc}$).
   - **Stateless Dual-Pathway Inference (`model.py`)**: Confidence-ratio blending between slow neocortical probabilities and `@njit` SWAR popcount episodic probabilities with zero internal state mutation during `predict`, `predict_proba`, or `evaluate`.

---

## Verified Benchmark Results

All benchmarks below were executed on **full 60,000 train / 10,000 test** datasets under strict `NumbaWarning` and `RuntimeWarning` error gates, with task IDs hidden at inference (`numpy==2.4.6`, `numba==0.68.1`).

### Full 60k/10k Split-MNIST (10 Seeds `0..9`, 5 Tasks × 2 Digits)

![Split-MNIST Accuracy vs Forgetting](docs/figures/split_mnist_accuracy_vs_forgetting.svg)

| Method | Avg Task Acc (%) | Forgetting (pp) | BWT (pp) | Episodic (KiB) | Total Resident Payload | Sparse Ops / Img | CPU Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MemCortex (Ours)** | **88.62 ± 0.43** | **4.51 ± 0.48** | **-4.51 ± 0.48** | **61.64** (`63,120 B`) | **0.9216 MB** (`921,567 B`) | **101,074** (`16.1x`) | **7.05 ± 0.31** |
| DER++-300 | 87.60 ± 0.74 | 14.68 ± 0.92 | -14.68 ± 0.92 | 933.11 | 2.5838 MB (`2,583,750 B`) | 203,264 | 20.88 ± 3.06 |
| Replay-300 | 83.11 ± 0.74 | 20.45 ± 0.98 | -20.45 ± 0.98 | 921.39 | 2.5718 MB (`2,571,750 B`) | 203,264 | 14.96 ± 1.01 |
| Budgeted Replay (`<=64 KiB`) | 38.31 ± 3.08 | 76.64 ± 3.85 | -76.64 ± 3.85 | 61.43 (`62,900 B`) | 1.6911 MB (`1,691,150 B`) | 203,264 | 15.79 ± 2.58 |
| LwF | 20.92 ± 1.41 | 98.35 ± 1.73 | -98.35 ± 1.73 | 0.00 | 2.4424 MB (`2,442,380 B`) | 203,264 | 15.92 ± 0.72 |
| Online EWC | 19.81 ± 0.03 | 99.72 ± 0.07 | -99.72 ± 0.07 | 0.00 | 3.2565 MB (`3,256,490 B`) | 203,264 | 14.42 ± 1.14 |
| Online SI | 19.79 ± 0.06 | 99.73 ± 0.04 | -99.73 ± 0.04 | 0.00 | 5.6989 MB (`5,698,850 B`) | 203,264 | 17.12 ± 2.13 |
| Naive SGD | 19.79 ± 0.07 | 99.74 ± 0.03 | -99.74 ± 0.03 | 0.00 | 1.6282 MB (`1,628,250 B`) | 203,264 | 9.37 ± 0.92 |

*(Reference MNEMA baseline target: `77.12%` accuracy, `6.53 pp` forgetting, `4.39 MB` resident arrays. MemCortex exceeds MNEMA by **+11.50 pp** accuracy, **-2.02 pp** lower forgetting, and **4.76x** smaller resident payload.)*

### Total Resident Memory vs. Accuracy

![Resident Memory vs Accuracy](docs/figures/resident_memory_vs_accuracy.svg)

### Full 60k/10k Split-Fashion-MNIST (3 Seeds `0..2`)

![Split-Fashion-MNIST Comparison](docs/figures/split_fashion_mnist_comparison.svg)

| Method | Avg Task Acc (%) | Forgetting (pp) | BWT (pp) | Episodic (KiB) | Total Resident Payload | CPU Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MemCortex (Ours)** | **74.63 ± 0.29** | **11.96 ± 0.90** | **-11.96 ± 0.90** | **61.64** (`63,120 B`) | **0.9203 MB** (`920,276 B`) | **6.99 ± 0.24** |
| DER++-300 | 74.70 ± 1.46 | 28.68 ± 1.76 | -28.68 ± 1.76 | 933.11 | 2.5838 MB (`2,583,750 B`) | 50.72 ± 17.56 |
| Replay-300 | 73.00 ± 1.48 | 31.02 ± 1.80 | -31.02 ± 1.80 | 921.39 | 2.5718 MB (`2,571,750 B`) | 20.72 ± 10.11 |
| Budgeted Replay (`<=64 KiB`) | 40.24 ± 1.27 | 73.47 ± 1.55 | -73.47 ± 1.55 | 61.43 (`62,900 B`) | 1.6911 MB (`1,691,150 B`) | 13.02 ± 1.44 |
| Online EWC | 19.95 ± 0.00 | 98.95 ± 0.14 | -98.95 ± 0.14 | 0.00 | 3.2565 MB | 14.56 ± 0.28 |
| Online SI | 19.95 ± 0.01 | 98.88 ± 0.05 | -98.88 ± 0.05 | 0.00 | 5.6989 MB | 17.00 ± 1.67 |
| Naive SGD | 19.94 ± 0.01 | 98.91 ± 0.08 | -98.91 ± 0.08 | 0.00 | 1.6283 MB | 9.43 ± 1.08 |
| LwF | 19.93 ± 0.02 | 98.94 ± 0.09 | -98.94 ± 0.09 | 0.00 | 2.4424 MB | 15.01 ± 0.25 |

### Streaming Concept Drift (3 Seeds `0..2`, 1,600 Steps, 4 Regimes)

| Method | Prequential Acc (%) | Post-Drift Acc (%) | Final Window Acc (%) | Episodic (KiB) | Total Resident (MB) | CPU Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DER++-300 | 53.72 ± 0.55 | 33.10 ± 1.66 | 67.00 ± 4.71 | 82.32 | 0.2256 | 0.18 ± 0.02 |
| Replay-300 | 53.10 ± 0.69 | 32.29 ± 0.49 | 65.17 ± 4.78 | 77.64 | 0.2208 | 0.10 ± 0.00 |
| Budgeted Replay (`<=64 KiB`) | 52.78 ± 0.17 | 30.90 ± 0.57 | 63.50 ± 5.40 | 63.92 | 0.2068 | 0.10 ± 0.00 |
| Naive SGD / EWC / SI / LwF | 52.15 ± 0.77 | 32.41 ± 1.56 | 64.67 ± 5.44 | 0.00 | 0.1413–0.4947 | 0.05–0.12 |
| **MemCortex (`streaming`)** | 40.41 ± 1.71 | 27.78 ± 2.95 | 35.83 ± 4.13 | **21.09** | 0.2224 | 0.65 ± 0.24 |

### Controlled Split-MNIST Ablations (Full 60k/10k, 3 Seeds `0..2`)

![Controlled Split-MNIST Ablation Impact](docs/figures/ablation_impact.svg)

| Variant | Avg Task Acc (%) | Forgetting (pp) | BWT (pp) | Active Sparsity (%) | Episodic (KiB) | Total Resident (MB) | CPU Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MemCortex** | **88.68 ± 0.32** | **4.65 ± 0.32** | **-4.65 ± 0.32** | **1.76** | 61.64 | 0.9202 | 6.36 ± 0.35 |
| w/o Dual Readout | 88.65 ± 0.15 | 4.30 ± 0.16 | -4.30 ± 0.16 | 1.76 | 61.64 | 0.9202 | 5.86 ± 0.06 |
| w/o Metaplasticity | 87.43 ± 0.64 | 7.76 ± 0.71 | -7.76 ± 0.71 | 1.76 | 61.64 | 0.9202 | 6.10 ± 0.03 |
| w/o Sleep Replay | 84.79 ± 0.73 | 14.04 ± 0.64 | -14.04 ± 0.64 | 1.76 | 61.64 | 0.9202 | 4.93 ± 0.08 |
| w/o k-WTA Sparsity (`k=1024`) | 70.96 ± 0.42 | 13.07 ± 1.00 | -13.07 ± 1.00 | 50.00 | 61.64 | 0.9202 | 36.26 ± 0.39 |

---

## Scope & Limitations

- **Fast Non-Stationary Concept Drift**: On synthetic 64-dim streams where old regimes become obsolete every 400 steps (`Concept Drift` table above), MemCortex's episodic consolidation and metaplastic anchors deliberately resist overwriting prior knowledge, causing it to adapt slower (`40.41%` prequential) than dense unconstrained MLP learners (`52.15%`–`53.72%`). MemCortex is designed for **class-incremental retention under tight memory caps**, not rapid regime-forgetting streams.
- **Fixed Sensory Receptive Fields**: The CSR Gabor/patch projection bank is randomly initialized and frozen without end-to-end backpropagation. On complex texture datasets such as Split-Fashion-MNIST (`74.63%`), accuracy is capped by linear separability of fixed V1-like patches compared to end-to-end convolutional backbones, though MemCortex matches unconstrained `DER++-300` (`74.70%`) with `15.1x` less episodic memory (`61.64 KiB` vs. `933.11 KiB`) and `2.4x` lower forgetting (`11.96 pp` vs. `28.68 pp`).
- **Two-Stage Readout Trade-Off**: Disabling the episodic readout at inference (`no_dual_readout`) yields nearly identical Split-MNIST accuracy (`88.65%` vs `88.68%`) because the slow neocortical head is already consolidated by stratified sleep replay from the `<= 64 KiB` episodic store; the episodic store's primary impact (`+3.89 pp` accuracy, `-9.39 pp` forgetting in `no_sleep`) comes from compressed replay rather than test-time voting alone.

---

## Contributing, Reproducing & Citation

- Run unit tests: `pytest -v` (enforces `NumbaWarning` as an error).
- Reproduce all benchmarks: `python experiments/run_benchmarks.py --mode full --seeds 0 1 2 3 4 5 6 7 8 9`
- Reproduce figures: `python experiments/plot_results.py`
- See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).
