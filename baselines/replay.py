"""Experience Replay baselines (shared reservoir implementation and Replay-300)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baselines.base import MLPContinualLearner, _sum_nbytes, mlp_backward_ce_njit
from memcortex.config import _require_int


class ReservoirReplayLearner(MLPContinualLearner):
    """Experience Replay with Vitter reservoir sampling over raw feature vectors."""

    def __init__(
        self,
        *args: Any,
        buffer_capacity: int = 300,
        replay_batch_size: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.buffer_capacity = _require_int("buffer_capacity", buffer_capacity, min_value=1)
        self.replay_batch_size = _require_int("replay_batch_size", replay_batch_size, min_value=1)

        self.buf_x = np.zeros((self.buffer_capacity, self.input_dim), dtype=np.float32)
        self.buf_y = np.full(self.buffer_capacity, -1, dtype=np.int64)
        self.buf_valid = np.zeros(self.buffer_capacity, dtype=np.uint8)
        self._total_seen_for_buf = 0
        self._has_old_samples = False

    def _before_task(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> None:
        del x, y
        self._has_old_samples = bool(np.any(self.buf_valid > 0))

    def _sample_slot_indices(self, n_pick: int) -> NDArray[np.intp] | None:
        valid_idx = np.flatnonzero(self.buf_valid == 1)
        if valid_idx.size == 0:
            return None
        return np.asarray(
            self._rng.choice(valid_idx, size=n_pick, replace=(valid_idx.size < n_pick)),
            dtype=np.intp,
        )

    def _sample_buffer(
        self,
        n_pick: int,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]] | None:
        pick = self._sample_slot_indices(n_pick)
        if pick is None:
            return None
        return (
            np.ascontiguousarray(self.buf_x[pick], dtype=np.float32),
            np.ascontiguousarray(self.buf_y[pick], dtype=np.int64),
        )

    def _compute_batch_grads(
        self,
        x_batch: NDArray[np.float32],
        y_batch: NDArray[np.int64],
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        dw1, db1, dw2, db2 = super()._compute_batch_grads(x_batch, y_batch)
        if self._has_old_samples:
            sampled = self._sample_buffer(self.replay_batch_size)
            if sampled is not None:
                rx, ry = sampled
                mlp_backward_ce_njit(
                    rx,
                    ry,
                    self.seen_mask,
                    self.w1,
                    self.b1,
                    self.w2,
                    self.b2,
                    dw1,
                    db1,
                    dw2,
                    db2,
                    1.0,
                )
        return dw1, db1, dw2, db2

    def _next_reservoir_slot(self) -> int | None:
        self._total_seen_for_buf += 1
        if self._total_seen_for_buf <= self.buffer_capacity:
            return self._total_seen_for_buf - 1
        j = int(self._rng.integers(0, self._total_seen_for_buf))
        return j if j < self.buffer_capacity else None

    def _insert_into_reservoir(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        logits: NDArray[np.float32] | None = None,
        buf_logits: NDArray[np.float32] | None = None,
    ) -> None:
        for i in range(int(x.shape[0])):
            slot = self._next_reservoir_slot()
            if slot is not None:
                self.buf_x[slot] = x[i]
                self.buf_y[slot] = y[i]
                self.buf_valid[slot] = 1
                if logits is not None and buf_logits is not None:
                    buf_logits[slot] = logits[i]

    def _after_task(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        *,
        consolidate: bool,
    ) -> None:
        del consolidate
        self._insert_into_reservoir(x, y)

    def _episodic_bytes(self) -> int:
        return _sum_nbytes(self.buf_x, self.buf_y, self.buf_valid)


class Replay300(ReservoirReplayLearner):
    """Standard Experience Replay baseline with a fixed 300-exemplar reservoir."""

    def __init__(self, *args: Any, buffer_capacity: int = 300, **kwargs: Any) -> None:
        super().__init__(*args, buffer_capacity=buffer_capacity, **kwargs)
