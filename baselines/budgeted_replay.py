"""Budgeted Experience Replay strictly capped at <= 65,536 bytes (64 KiB)."""

from __future__ import annotations

from typing import Any

from baselines.replay import ReservoirReplayLearner
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES


class BudgetedReplay(ReservoirReplayLearner):
    """Raw-feature Reservoir Experience Replay strictly bounded to <= 65,536 bytes."""

    def __init__(
        self,
        input_dim: int = 784,
        n_classes: int = 10,
        *,
        max_episodic_bytes: int = EPISODIC_HARD_LIMIT_BYTES,
        **kwargs: Any,
    ) -> None:
        if max_episodic_bytes <= 0 or max_episodic_bytes > EPISODIC_HARD_LIMIT_BYTES:
            raise ValueError(
                f"max_episodic_bytes must be in (0, {EPISODIC_HARD_LIMIT_BYTES}], "
                f"got {max_episodic_bytes!r}"
            )
        bytes_per_sample = int(input_dim) * 4 + 8 + 1
        capacity = max(1, int(max_episodic_bytes) // bytes_per_sample)
        super().__init__(
            input_dim=input_dim,
            n_classes=n_classes,
            buffer_capacity=capacity,
            **kwargs,
        )
        if self._episodic_bytes() > max_episodic_bytes:
            raise ValueError(
                f"BudgetedReplay buffer ({self._episodic_bytes()} B) exceeds {max_episodic_bytes} B"
            )
