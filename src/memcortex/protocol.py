"""Runtime-checkable protocol defining the shared ContinualLearner contract."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray


@runtime_checkable
class ContinualLearnerProtocol(Protocol):
    """Unified continual learning interface shared by MemCortex and all baselines."""

    def fit_task(
        self,
        x: ArrayLike,
        y: ArrayLike,
        *,
        task_id: int | None = None,
        epochs: int | None = None,
        consolidate: bool = True,
        replay_steps: int | None = None,
    ) -> dict[str, Any]:
        """Train sequentially on one task without leaking task IDs into inference."""
        ...

    def partial_fit(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Perform a single lightweight online update for streaming evaluation."""
        ...

    def predict_proba(self, x: ArrayLike) -> NDArray[np.float32]:
        """Predict task-agnostic class probabilities without mutating internal state."""
        ...

    def predict(self, x: ArrayLike) -> NDArray[np.int64]:
        """Predict task-agnostic class indices without mutating internal state."""
        ...

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Statelessly evaluate accuracy, per-class accuracy, memory, and sparse ops."""
        ...

    def resident_bytes(self) -> dict[str, Any]:
        """Return exact ``.nbytes`` across all resident NumPy arrays."""
        ...

    def active_synaptic_ops_per_image(self) -> dict[str, int | float]:
        """Return per-image synaptic multiply-accumulate counts (stateless)."""
        ...
