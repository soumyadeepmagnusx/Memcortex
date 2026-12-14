# MemCortex

CPU-native neuromorphic continual learning framework built in pure Python 3.11+, NumPy, and Numba (`@njit`) with zero PyTorch or TensorFlow dependencies.

## Design Goals

- **Class-Incremental Accuracy**: > 80.0% on full 60k/10k Split-MNIST (task-agnostic inference).
- **Forgetting**: < 6.0%.
- **Episodic Store Budget**: strictly <= 65,536 bytes (64 KiB) via bit-packed SDR storage.
- **Total Resident Array Payload**: < 4.0 MB exact across all resident NumPy buffers.
- **Stateless Inference**: `predict` and `evaluate` perform zero state mutations.

## Repository Layout

- `src/memcortex/` — Core framework package (`Config`, k-WTA SDR encoder, dual-pathway learner)
- `baselines/` — Continual learning baseline implementations
- `experiments/` — Reproducible continual learning benchmarks and ablations
- `tests/` — Verification suite with strict `NumbaWarning` error gating
- `examples/` — Runnable usage demos
- `docs/` — Architecture notes and technical documentation
