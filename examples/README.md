# Examples

- [quickstart.py](quickstart.py) — Sequential 3-task continual learning demo reporting accuracy, `<= 64 KiB` episodic memory, `< 4.0 MB` resident footprint, and sparse synaptic op compression.
- [checkpoint_and_eval.py](checkpoint_and_eval.py) — `Config` JSON serialization, pickle-free `.npz` checkpointing (`allow_pickle=False`), deterministic RNG resume, and per-class evaluation.

Run directly from the repository root:

```bash
python examples/quickstart.py
python examples/checkpoint_and_eval.py
```
