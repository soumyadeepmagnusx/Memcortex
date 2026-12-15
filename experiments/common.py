"""Shared dataset loaders, continual-learning evaluators, and atomic artifact helpers."""

from __future__ import annotations

import csv
import gzip
import json
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from baselines import (
    DERPP300,
    BudgetedReplay,
    LwF,
    NaiveSGD,
    OnlineEWC,
    OnlineSI,
    Replay300,
)
from numpy.typing import NDArray

from memcortex import Config, DualPathwayModel

SPLIT_TASKS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))

ALL_LEARNER_NAMES: tuple[str, ...] = (
    "MemCortex",
    "NaiveSGD",
    "OnlineEWC",
    "OnlineSI",
    "LwF",
    "BudgetedReplay",
    "Replay300",
    "DERPP300",
)

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
FMNIST_BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FMNIST_FILES: dict[str, str] = {
    "x_tr": "train-images-idx3-ubyte.gz",
    "y_tr": "train-labels-idx1-ubyte.gz",
    "x_te": "t10k-images-idx3-ubyte.gz",
    "y_te": "t10k-labels-idx1-ubyte.gz",
}


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write formatted JSON to disk."""
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write a list of uniform summary dictionaries as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    fieldnames = list(rows[0].keys())
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _load_vision_npz(
    path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    with np.load(path, allow_pickle=False) as data:
        if "X_train" in data:
            x_tr = np.asarray(data["X_train"], dtype=np.float32).reshape(-1, 784)
            y_tr = np.asarray(data["y_train"], dtype=np.int64)
            x_te = np.asarray(data["X_test"], dtype=np.float32).reshape(-1, 784)
            y_te = np.asarray(data["y_test"], dtype=np.int64)
        elif "x_train" in data:
            x_tr = np.asarray(data["x_train"], dtype=np.float32).reshape(-1, 784)
            y_tr = np.asarray(data["y_train"], dtype=np.int64)
            x_te = np.asarray(data["x_test"], dtype=np.float32).reshape(-1, 784)
            y_te = np.asarray(data["y_test"], dtype=np.int64)
        else:
            raise KeyError(f"Unrecognized vision archive keys in {path}: {list(data.keys())}")
    if float(x_tr.max()) > 1.5:
        x_tr /= np.float32(255.0)
        x_te /= np.float32(255.0)
    return x_tr, y_tr, x_te, y_te


def make_synthetic_vision_dataset(
    *,
    variant: str = "mnist",
    seed: int = 0,
    n_train_per_class: int = 400,
    n_test_per_class: int = 100,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    """Generate structured 28x28 10-class synthetic images for offline CI runs."""
    rng = np.random.default_rng(seed + (1000 if variant == "fashion" else 0))
    templates = np.zeros((10, 28, 28), dtype=np.float32)

    for c in range(10):
        if variant == "fashion":
            # Distinct spatial silhouette motifs per class
            r0 = 3 + (c // 2) * 4
            c0 = 4 + (c % 2) * 10
            templates[c, r0 : r0 + 7, c0 : c0 + 10] = 0.9
            templates[c, 6:22, 11 + (c % 5) : 14 + (c % 5)] = 0.75
        else:
            r0 = 4 + (c % 5) * 3
            c0 = 4 + (c // 5) * 10
            templates[c, r0 : r0 + 8, c0 : c0 + 8] = 1.0
            templates[c, 5 + c : 7 + c, 5:23] = 0.75

    def _sample(n_per: int) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        xs, ys = [], []
        for c in range(10):
            base = templates[c].reshape(1, 784)
            noise = rng.normal(0.0, 0.22, size=(n_per, 784)).astype(np.float32)
            xs.append(np.clip(base + noise, 0.0, 1.0))
            ys.append(np.full(n_per, c, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    x_tr, y_tr = _sample(n_train_per_class)
    x_te, y_te = _sample(n_test_per_class)
    return x_tr, y_tr, x_te, y_te


def _resolve_vision_cache(
    data_path: str | Path | None,
    env_var: str,
    cache_filename: str,
) -> Path | None:
    """Locate the first existing cached ``.npz`` path across explicit, env, and home dirs."""
    candidates: list[Path] = []
    if data_path is not None:
        candidates.append(Path(data_path))
    env_path = os.environ.get(env_var)
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("experiments/.cache") / cache_filename,
            Path.home() / ".cache" / "memcortex" / cache_filename,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_mnist_dataset(
    data_path: str | Path | None = None,
    *,
    synthetic: bool = False,
    n_train_per_class: int | None = None,
    n_test_per_class: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    """Load 60k/10k MNIST from disk/cache/URL or synthetic offline fallback."""
    if synthetic:
        return make_synthetic_vision_dataset(
            variant="mnist",
            n_train_per_class=n_train_per_class or 400,
            n_test_per_class=n_test_per_class or 100,
        )

    cached = _resolve_vision_cache(data_path, "MEMCORTEX_MNIST_PATH", "mnist_784.npz")
    if cached is not None:
        x_tr, y_tr, x_te, y_te = _load_vision_npz(cached)
        return _maybe_subsample(x_tr, y_tr, x_te, y_te, n_train_per_class, n_test_per_class)

    cache_target = Path("experiments/.cache/mnist_784.npz")
    cache_target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MNIST_URL, cache_target)
    x_tr, y_tr, x_te, y_te = _load_vision_npz(cache_target)
    return _maybe_subsample(x_tr, y_tr, x_te, y_te, n_train_per_class, n_test_per_class)


def _parse_idx_images(gz_bytes: bytes) -> NDArray[np.float32]:
    raw = gzip.decompress(gz_bytes)
    magic, n_img, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"Invalid IDX image magic {magic}")
    arr = np.frombuffer(raw[16:], dtype=np.uint8).reshape(n_img, rows * cols)
    return (arr.astype(np.float32) / np.float32(255.0)).copy()


def _parse_idx_labels(gz_bytes: bytes) -> NDArray[np.int64]:
    raw = gzip.decompress(gz_bytes)
    magic, n_lbl = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"Invalid IDX label magic {magic}")
    arr = np.frombuffer(raw[8:], dtype=np.uint8).reshape(n_lbl)
    return arr.astype(np.int64, copy=True)


def load_fashion_mnist_dataset(
    data_path: str | Path | None = None,
    *,
    synthetic: bool = False,
    n_train_per_class: int | None = None,
    n_test_per_class: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    """Load 60k/10k Fashion-MNIST from disk/cache/IDX download or synthetic fallback."""
    if synthetic:
        return make_synthetic_vision_dataset(
            variant="fashion",
            n_train_per_class=n_train_per_class or 400,
            n_test_per_class=n_test_per_class or 100,
        )

    cached = _resolve_vision_cache(data_path, "MEMCORTEX_FMNIST_PATH", "fashion_mnist.npz")
    if cached is not None:
        x_tr, y_tr, x_te, y_te = _load_vision_npz(cached)
        return _maybe_subsample(x_tr, y_tr, x_te, y_te, n_train_per_class, n_test_per_class)

    cache_target = Path("experiments/.cache/fashion_mnist.npz")
    cache_target.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes: dict[str, bytes] = {}
    for key, fname in FMNIST_FILES.items():
        with urllib.request.urlopen(FMNIST_BASE_URL + fname, timeout=60) as resp:
            raw_bytes[key] = resp.read()
    x_tr = _parse_idx_images(raw_bytes["x_tr"])
    y_tr = _parse_idx_labels(raw_bytes["y_tr"])
    x_te = _parse_idx_images(raw_bytes["x_te"])
    y_te = _parse_idx_labels(raw_bytes["y_te"])
    np.savez(cache_target, X_train=x_tr, y_train=y_tr, X_test=x_te, y_test=y_te)
    return _maybe_subsample(x_tr, y_tr, x_te, y_te, n_train_per_class, n_test_per_class)


def _maybe_subsample(
    x_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64],
    x_te: NDArray[np.float32],
    y_te: NDArray[np.int64],
    n_train_per_class: int | None,
    n_test_per_class: int | None,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    if n_train_per_class is None and n_test_per_class is None:
        return x_tr, y_tr, x_te, y_te
    rng = np.random.default_rng(0)

    def _cap(
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        limit: int | None,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        if limit is None:
            return x, y
        keep: list[NDArray[np.intp]] = []
        for cls in np.unique(y):
            idx = np.flatnonzero(y == cls)
            if idx.size > limit:
                idx = rng.choice(idx, size=limit, replace=False)
            keep.append(idx)
        sel = np.concatenate(keep)
        return np.ascontiguousarray(x[sel], dtype=np.float32), np.ascontiguousarray(
            y[sel], dtype=np.int64
        )

    x_tr_s, y_tr_s = _cap(x_tr, y_tr, n_train_per_class)
    x_te_s, y_te_s = _cap(x_te, y_te, n_test_per_class)
    return x_tr_s, y_tr_s, x_te_s, y_te_s


def generate_concept_drift_stream(
    *,
    seed: int = 42,
    n_steps: int = 1600,
    input_dim: int = 64,
    n_classes: int = 4,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Generate a 4-regime streaming concept-drift sequence with smooth + abrupt shifts."""
    rng = np.random.default_rng(seed)
    n_regimes = 4
    regime_protos = np.empty((n_regimes, n_classes, input_dim), dtype=np.float32)
    for r in range(n_regimes):
        raw = rng.standard_normal((n_classes, input_dim)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        regime_protos[r] = raw / np.maximum(norms, np.float32(1e-8))

    x_stream = np.empty((n_steps, input_dim), dtype=np.float32)
    y_stream = np.empty(n_steps, dtype=np.int64)
    regimes = np.empty(n_steps, dtype=np.int64)

    steps_per_regime = max(1, n_steps // n_regimes)
    for step in range(n_steps):
        regime = min(n_regimes - 1, step // steps_per_regime)
        next_regime = (regime + 1) % n_regimes
        pos_in_regime = float(step % steps_per_regime) / float(steps_per_regime)
        drift_blend = np.float32(0.25 * pos_in_regime)

        cls = int(rng.integers(0, n_classes))
        proto = (
            (np.float32(1.0) - drift_blend) * regime_protos[regime, cls]
            + drift_blend * regime_protos[next_regime, cls]
        )
        noise = rng.normal(0.0, 0.28, size=input_dim).astype(np.float32)
        x_stream[step] = proto + noise
        y_stream[step] = cls
        regimes[step] = regime

    return x_stream, y_stream, regimes


def build_learner(
    name: str,
    *,
    input_dim: int,
    n_classes: int,
    seed: int,
    vision: bool = True,
    quick: bool = False,
) -> Any:
    """Instantiate MemCortex or any baseline learner with unified hyperparameters."""
    if name == "MemCortex":
        cfg = (
            Config.vision_28x28(n_classes=n_classes, seed=seed)
            if vision
            else Config.streaming(input_dim=input_dim, n_classes=n_classes, seed=seed)
        )
        return DualPathwayModel.from_config(cfg)

    hidden_dim = 128 if quick else 256
    epochs = 2 if (quick and vision) else (3 if vision else 1)
    lr = 0.08 if vision else 0.06

    common_kwargs: dict[str, Any] = {
        "input_dim": input_dim,
        "n_classes": n_classes,
        "hidden_dim": hidden_dim,
        "lr": lr,
        "epochs": epochs,
        "batch_size": 64 if vision else 32,
        "seed": seed,
    }
    if name == "NaiveSGD":
        return NaiveSGD(**common_kwargs)
    if name == "OnlineEWC":
        return OnlineEWC(**common_kwargs, ewc_lambda=10.0)
    if name == "OnlineSI":
        return OnlineSI(**common_kwargs, si_lambda=0.5, damping=0.1)
    if name == "LwF":
        return LwF(**common_kwargs, distill_temp=2.0, distill_weight=1.0)
    if name == "BudgetedReplay":
        return BudgetedReplay(**common_kwargs)
    if name == "Replay300":
        return Replay300(**common_kwargs, buffer_capacity=300)
    if name == "DERPP300":
        return DERPP300(**common_kwargs, buffer_capacity=300, alpha=0.2, beta=0.5)
    raise ValueError(f"Unknown learner name {name!r}; expected one of {ALL_LEARNER_NAMES}")


def evaluate_split_learner(
    learner: Any,
    x_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64],
    x_te: NDArray[np.float32],
    y_te: NDArray[np.int64],
    *,
    tasks: tuple[tuple[int, int], ...] = SPLIT_TASKS,
    consolidate: bool = True,
) -> dict[str, Any]:
    """Run task-incremental training + task-agnostic evaluation across ``tasks``."""
    n_tasks = len(tasks)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    t_start = time.perf_counter()

    for task_id, (c0, c1) in enumerate(tasks):
        tr_mask = (y_tr == c0) | (y_tr == c1)
        learner.fit_task(x_tr[tr_mask], y_tr[tr_mask], task_id=task_id, consolidate=consolidate)
        for eval_id in range(task_id + 1):
            ec0, ec1 = tasks[eval_id]
            te_mask = (y_te == ec0) | (y_te == ec1)
            acc_matrix[task_id, eval_id] = float(
                learner.evaluate(x_te[te_mask], y_te[te_mask])["accuracy_pct"]
            )

    full_eval = learner.evaluate(x_te, y_te)
    rb = learner.resident_bytes()
    ops = learner.active_synaptic_ops_per_image()
    elapsed_s = time.perf_counter() - t_start

    final_avg_task_acc = float(acc_matrix[-1, :].mean())
    bwt_pp = (
        float(np.mean([acc_matrix[-1, k] - acc_matrix[k, k] for k in range(n_tasks - 1)]))
        if n_tasks > 1
        else 0.0
    )
    forgetting_pp = (
        float(np.mean([acc_matrix[k, k] - acc_matrix[-1, k] for k in range(n_tasks - 1)]))
        if n_tasks > 1
        else 0.0
    )

    return {
        "final_avg_task_acc_pct": final_avg_task_acc,
        "overall_acc_pct": float(full_eval["accuracy_pct"]),
        "bwt_pp": bwt_pp,
        "forgetting_pp": forgetting_pp,
        "final_task_accs_pct": [float(v) for v in acc_matrix[-1, :]],
        "episodic_bytes": int(rb["episodic_bytes"]),
        "episodic_kib": float(rb["episodic_bytes"]) / 1024.0,
        "total_resident_bytes": int(rb["total_bytes"]),
        "total_resident_mb": float(rb["total_mb"]),
        "ops_per_image": int(ops["total_synaptic_ops"]),
        "ops_compression_ratio": float(ops["ops_compression_ratio"]),
        "cpu_time_s": elapsed_s,
    }


def evaluate_concept_drift_learner(
    learner: Any,
    x_stream: NDArray[np.float32],
    y_stream: NDArray[np.int64],
    regimes: NDArray[np.int64],
    *,
    chunk_size: int = 32,
) -> dict[str, Any]:
    """Run prequential test-then-train evaluation over a 4-regime drift stream."""
    n_steps = int(x_stream.shape[0])
    correct = np.zeros(n_steps, dtype=np.float64)
    t_start = time.perf_counter()

    for start in range(0, n_steps, chunk_size):
        end = min(n_steps, start + chunk_size)
        xb = x_stream[start:end]
        yb = y_stream[start:end]
        if start > 0:
            preds = learner.predict(xb)
            correct[start:end] = (preds == yb).astype(np.float64)
        learner.partial_fit(xb, yb)

    elapsed_s = time.perf_counter() - t_start
    eval_slice = correct[chunk_size:] if n_steps > chunk_size else correct
    prequential_acc = float(eval_slice.mean() * 100.0)

    # Post-drift recovery windows (first 96 steps after each regime boundary)
    boundaries = np.flatnonzero(np.diff(regimes) != 0) + 1
    post_drift_scores: list[float] = []
    window = max(chunk_size, min(96, n_steps // 16))
    for b_idx in boundaries:
        sl = correct[int(b_idx) : min(n_steps, int(b_idx) + window)]
        if sl.size > 0:
            post_drift_scores.append(float(sl.mean() * 100.0))
    post_drift_acc = (
        float(np.mean(post_drift_scores)) if post_drift_scores else prequential_acc
    )

    final_win = max(chunk_size, min(200, n_steps // 4))
    final_window_acc = float(correct[-final_win:].mean() * 100.0)

    rb = learner.resident_bytes()
    ops = learner.active_synaptic_ops_per_image()
    return {
        "prequential_acc_pct": prequential_acc,
        "post_drift_acc_pct": post_drift_acc,
        "final_window_acc_pct": final_window_acc,
        "episodic_bytes": int(rb["episodic_bytes"]),
        "episodic_kib": float(rb["episodic_bytes"]) / 1024.0,
        "total_resident_bytes": int(rb["total_bytes"]),
        "total_resident_mb": float(rb["total_mb"]),
        "ops_per_image": int(ops["total_synaptic_ops"]),
        "ops_compression_ratio": float(ops["ops_compression_ratio"]),
        "cpu_time_s": elapsed_s,
    }
