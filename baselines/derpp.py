"""Dark Experience Replay++ (DER++-300) baseline with logit distillation."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baselines.base import (
    mlp_backward_ce_njit,
    mlp_backward_mse_logits_njit,
    mlp_forward_logits_njit,
)
from baselines.replay import ReservoirReplayLearner


class DERPP300(ReservoirReplayLearner):
    """Dark Experience Replay++ storing 300 exemplars with dark logits."""

    def __init__(
        self,
        *args: Any,
        buffer_capacity: int = 300,
        alpha: float = 0.2,
        beta: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, buffer_capacity=buffer_capacity, **kwargs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.buf_logits = np.zeros((self.buffer_capacity, self.n_classes), dtype=np.float32)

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
        # Bypass ReservoirReplayLearner's 1.0 CE replay to apply DER++ (alpha MSE + beta CE)
        dw1, db1, dw2, db2 = self._zero_grads()
        mlp_backward_ce_njit(
            x_batch,
            y_batch,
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
        if self._has_old_samples:
            valid_idx = np.flatnonzero(self.buf_valid == 1)
            if valid_idx.size > 0:
                n_pick = self.replay_batch_size
                pick_mse = self._rng.choice(
                    valid_idx, size=n_pick, replace=(valid_idx.size < n_pick)
                )
                rx_mse = np.ascontiguousarray(self.buf_x[pick_mse], dtype=np.float32)
                rz_mse = np.ascontiguousarray(self.buf_logits[pick_mse], dtype=np.float32)
                mlp_backward_mse_logits_njit(
                    rx_mse,
                    rz_mse,
                    self.w1,
                    self.b1,
                    self.w2,
                    self.b2,
                    dw1,
                    db1,
                    dw2,
                    db2,
                    self.alpha,
                )

                pick_ce = self._rng.choice(
                    valid_idx, size=n_pick, replace=(valid_idx.size < n_pick)
                )
                rx_ce = np.ascontiguousarray(self.buf_x[pick_ce], dtype=np.float32)
                ry_ce = np.ascontiguousarray(self.buf_y[pick_ce], dtype=np.int64)
                mlp_backward_ce_njit(
                    rx_ce,
                    ry_ce,
                    self.seen_mask,
                    self.w1,
                    self.b1,
                    self.w2,
                    self.b2,
                    dw1,
                    db1,
                    dw2,
                    db2,
                    self.beta,
                )
        return dw1, db1, dw2, db2

    def _after_task(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        *,
        consolidate: bool,
    ) -> None:
        del consolidate
        logits = mlp_forward_logits_njit(x, self.w1, self.b1, self.w2, self.b2)
        self._insert_into_reservoir(x, y, logits=logits, buf_logits=self.buf_logits)

    def _episodic_bytes(self) -> int:
        return super()._episodic_bytes() + int(self.buf_logits.nbytes)
