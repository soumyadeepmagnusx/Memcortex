"""Budgeted Experience Replay strictly capped at <= 65,536 bytes (64 KiB)."""

from __future__ import annotations

from typing import Any

from baselines.replay import ReservoirReplayLearner
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, _require_int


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
        input_dim = _require_int("input_dim", input_dim, min_value=1)
        max_episodic_bytes = _require_int(
            "max_episodic_bytes",
            max_episodic_bytes,
            min_value=1,
            max_value=EPISODIC_HARD_LIMIT_BYTES,
        )
        bytes_per_sample = input_dim * 4 + 8 + 1
        if bytes_per_sample > max_episodic_bytes:
            raise ValueError(
                f"Single sample ({bytes_per_sample} B) exceeds max_episodic_bytes "
                f"({max_episodic_bytes} B)"
            )
        capacity = max_episodic_bytes // bytes_per_sample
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
