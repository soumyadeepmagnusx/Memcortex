# Contributing to MemCortex

Thank you for contributing to MemCortex!

## Engineering Invariants

Any pull request modifying `src/memcortex/`, `baselines/`, or `experiments/` must preserve:

1. **Zero Deep Learning Dependencies**: Core and benchmarks rely solely on Python 3.11+, NumPy (`>=1.26,<2.5`), and Numba (`@njit`). Do not import `torch`, `tensorflow`, or `jax`.
2. **Strict Warning Gates**: No `NumbaWarning` or `RuntimeWarning` may be emitted during tests or benchmarks (`pytest` treats `NumbaWarning` as an error).
3. **Episodic Hard Cap (`<= 65,536` bytes)**: `EpisodicMemoryStore.nbytes()` must never exceed `65,536` bytes (`64 KiB`).
4. **Total Resident Payload (`< 4.0 MB`)**: `DualPathwayModel.resident_bytes()["total_bytes"]` must remain strictly `< 4,000,000` bytes on all built-in presets.
5. **100% Stateless Inference**: `predict_proba()`, `predict()`, and `evaluate()` must never mutate model weights, episodic buffers, RNG state, or counters.
6. **Pickle-Free Persistence**: Checkpoints saved by `save()` and loaded by `load()` must strictly pass `allow_pickle=False`.

## Local Verification

```bash
ruff check .
mypy
pytest --cov=memcortex -v
python -m memcortex info
python -m memcortex quickstart
```
