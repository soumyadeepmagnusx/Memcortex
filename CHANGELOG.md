# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed & Improved
- Added `@runtime_checkable` `ContinualLearnerProtocol` (`src/memcortex/protocol.py`) shared across `DualPathwayModel` and all baselines.
- Centralized `masked_softmax()` and `evaluate_predictions()` helpers (`src/memcortex/_math.py`), eliminating duplicated softmax and metric loops across `memcortex` and `baselines/`.
- Hardened `Config` (`_require_int` / `_require_float` rejecting boolean bypasses and unknown `from_dict` keys, plus `from_json` array handling) and baseline hyperparameter validation.
- Optimized `EpisodicMemoryStore.write_batch()` slot tracking, added informative `__repr__` helpers, and hardened `.npz` checkpoint shape/CSR/UTF-8 integrity validation in `DualPathwayModel.load()`.
- Consolidated shared Split-task evaluation loops across `experiments/common.py`, `experiments/ablation_study.py`, and `experiments/validate_split_mnist.py`, fixed `benchmark-quick` to run `Config.lightweight()`, and added `--version` CLI flag.
- Typed `NumbaKernel` (with `.py_func` parity) and expanded unit/edge/parity coverage across the core package.
- Updated repository URLs, CI badge, and `pyproject.toml` `[project.urls]` for `https://github.com/soumyadeepmagnusx/Memcortex`.

## [0.1.0] - 2026-12-14

### Added
- **Core Architecture**:
  - `Config` dataclass with `vision_28x28`, `streaming`, and `lightweight` presets, strict `__post_init__` validation, and JSON round-trip serialization (`to_json` / `from_json`).
  - `KWTASparseEncoder`: contrast-normalized multi-scale 2D Gabor + random patch + global sparse CSR encoder with `@njit` L1 min-heap exact $k$-WTA selection (`1.76%` active spikes) and strict NaN/Inf guards.
  - `EpisodicMemoryStore`: `<= 64 KiB` (`63,120 B`) bit-packed Kanerva/Hopfield prototype store with `@njit` 64-bit SWAR popcount, surprise-gated writes, class-balanced eviction, stratified wake-sleep replay, and `summary()`.
  - `MetaplasticConsolidator`: three-factor Hebbian/STDP updates with surprise neuromodulation (`neuromod_gain`) and per-synapse metaplastic anchors ($\Omega$).
  - `DualPathwayModel` (`MemCortex`): confidence-weighted dual-pathway learner with 100% stateless `predict_proba` / `predict` / `evaluate`, exact `resident_bytes()` auditing (`0.92 MB`), active sparse op counters (`16.1x` ops compression), and pickle-free `.npz` `save()` / `load()` preserving `PCG64` RNG state.
- **Baselines (`baselines/`)**:
  - Shared `ContinualLearner` API and BLAS/Numba `MLPContinualLearner` with `NaiveSGD`, `OnlineEWC`, `OnlineSI`, `LwF`, `BudgetedReplay` (`<= 64 KiB`), `Replay300`, and `DERPP300`.
- **Benchmarks, Plots & Developer Experience**:
  - Resumable multi-benchmark runner (`experiments/run_benchmarks.py`) with `--mode quick` / `--mode full`, `--synthetic` CI fallback, and atomic per-seed JSON/CSV checkpointing across Split-MNIST (`10` seeds), Split-Fashion-MNIST (`3` seeds), and Streaming Concept Drift (`3` seeds).
  - Controlled Split-MNIST ablation runner (`experiments/ablation_study.py`).
  - Zero-dependency SVG generator (`experiments/plot_results.py`) outputting `docs/figures/*.svg`.
  - CLI (`python -m memcortex` / `memcortex`: `info`, `quickstart`, `benchmark-quick`, `benchmark-ablation`), runnable `examples/`, `docs/TECHNICAL_REPORT.md`, `docs/technical_report.pdf`, and GitHub Actions CI across Python 3.11, 3.12, and 3.13.
