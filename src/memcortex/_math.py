"""Shared numerical helpers for stateless continual learning inference."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def evaluate_predictions(
    preds: NDArray[np.int64],
    targets: NDArray[np.int64],
    *,
    resident_bytes: dict[str, Any],
    ops_per_image: dict[str, int | float],
) -> dict[str, Any]:
    """Compute overall/per-class accuracy metrics paired with memory and sparse op stats."""
    correct = preds == targets
    accuracy = float(correct.mean())

    per_class: dict[int, float] = {}
    for cls in np.unique(targets):
        c = int(cls)
        mask = targets == c
        per_class[c] = float(correct[mask].mean())

    return {
        "accuracy": accuracy,
        "accuracy_pct": accuracy * 100.0,
        "n_samples": int(targets.shape[0]),
        "per_class_accuracy": per_class,
        "resident_bytes": resident_bytes,
        "ops_per_image": ops_per_image,
    }


def masked_softmax(
    logits: NDArray[np.float32],
    unseen_mask: NDArray[np.bool_],
    *,
    inplace: bool = False,
) -> NDArray[np.float32]:
    """Compute numerically stable ``float32`` softmax restricted to seen classes.

    If every class is masked out, falls back cleanly to a uniform distribution.
    """
    n_samples, n_classes = logits.shape
    if bool(np.all(unseen_mask)):
        return np.full(
            (n_samples, n_classes),
            np.float32(1.0 / float(max(1, n_classes))),
            dtype=np.float32,
        )

    work = logits if inplace else np.array(logits, dtype=np.float32, copy=True)
    work[:, unseen_mask] = np.float32(-1e9)
    shifted = work - work.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs[:, unseen_mask] = np.float32(0.0)
    denom = np.maximum(probs.sum(axis=1, keepdims=True), np.float32(1e-12))
    return np.asarray(probs / denom, dtype=np.float32)
