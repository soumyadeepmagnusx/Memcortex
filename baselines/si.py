"""Online Synaptic Intelligence (SI) continual learning baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baselines.base import MLPContinualLearner, _sum_nbytes
from memcortex.config import _require_float


class OnlineSI(MLPContinualLearner):
    """Online Synaptic Intelligence tracking parameter path integrals across tasks."""

    def __init__(
        self,
        *args: Any,
        si_lambda: float = 0.5,
        damping: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.si_lambda = _require_float("si_lambda", si_lambda, min_value=0.0)
        self.damping = _require_float("damping", damping, min_value=0.0, inclusive_min=False)

        self.omega_w1 = np.zeros_like(self.w1)
        self.omega_b1 = np.zeros_like(self.b1)
        self.omega_w2 = np.zeros_like(self.w2)
        self.omega_b2 = np.zeros_like(self.b2)

        self.path_w1 = np.zeros_like(self.w1)
        self.path_b1 = np.zeros_like(self.b1)
        self.path_w2 = np.zeros_like(self.w2)
        self.path_b2 = np.zeros_like(self.b2)

        self.task_start_w1 = self.w1.copy()
        self.task_start_b1 = self.b1.copy()
        self.task_start_w2 = self.w2.copy()
        self.task_start_b2 = self.b2.copy()

        self.anchor_w1 = self.w1.copy()
        self.anchor_b1 = self.b1.copy()
        self.anchor_w2 = self.w2.copy()
        self.anchor_b2 = self.b2.copy()

        self._prev_w1 = self.w1.copy()
        self._prev_b1 = self.b1.copy()
        self._prev_w2 = self.w2.copy()
        self._prev_b2 = self.b2.copy()
        self._last_grads: tuple[
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
        ] | None = None

    def _before_task(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> None:
        del x, y
        self._last_grads = None
        self.path_w1.fill(0.0)
        self.path_b1.fill(0.0)
        self.path_w2.fill(0.0)
        self.path_b2.fill(0.0)
        np.copyto(self.task_start_w1, self.w1)
        np.copyto(self.task_start_b1, self.b1)
        np.copyto(self.task_start_w2, self.w2)
        np.copyto(self.task_start_b2, self.b2)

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
        np.copyto(self._prev_w1, self.w1)
        np.copyto(self._prev_b1, self.b1)
        np.copyto(self._prev_w2, self.w2)
        np.copyto(self._prev_b2, self.b2)

        dw1, db1, dw2, db2 = super()._compute_batch_grads(x_batch, y_batch)
        self._last_grads = (dw1.copy(), db1.copy(), dw2.copy(), db2.copy())

        if self.tasks_fitted > 0:
            lam = np.float32(self.si_lambda)
            dw1 += lam * self.omega_w1 * (self.w1 - self.anchor_w1)
            db1 += lam * self.omega_b1 * (self.b1 - self.anchor_b1)
            dw2 += lam * self.omega_w2 * (self.w2 - self.anchor_w2)
            db2 += lam * self.omega_b2 * (self.b2 - self.anchor_b2)
        return dw1, db1, dw2, db2

    def _after_batch(self, x_batch: NDArray[np.float32], y_batch: NDArray[np.int64]) -> None:
        del x_batch, y_batch
        if self._last_grads is None:
            return
        g1, gb1, g2, gb2 = self._last_grads
        self.path_w1 += -g1 * (self.w1 - self._prev_w1)
        self.path_b1 += -gb1 * (self.b1 - self._prev_b1)
        self.path_w2 += -g2 * (self.w2 - self._prev_w2)
        self.path_b2 += -gb2 * (self.b2 - self._prev_b2)

    def _after_task(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        *,
        consolidate: bool,
    ) -> None:
        del x, y
        if not consolidate:
            return
        xi = np.float32(self.damping)
        pairs = (
            (self.omega_w1, self.path_w1, self.w1, self.task_start_w1, self.anchor_w1),
            (self.omega_b1, self.path_b1, self.b1, self.task_start_b1, self.anchor_b1),
            (self.omega_w2, self.path_w2, self.w2, self.task_start_w2, self.anchor_w2),
            (self.omega_b2, self.path_b2, self.b2, self.task_start_b2, self.anchor_b2),
        )
        for omega, path, cur, start, anchor in pairs:
            delta = cur - start
            omega += np.maximum(np.float32(0.0), path / (delta * delta + xi))
            np.minimum(omega, np.float32(5.0), out=omega)
            np.copyto(anchor, cur)

    def _extra_slow_bytes(self) -> int:
        return _sum_nbytes(
            self.omega_w1,
            self.omega_b1,
            self.omega_w2,
            self.omega_b2,
            self.path_w1,
            self.path_b1,
            self.path_w2,
            self.path_b2,
            self.task_start_w1,
            self.task_start_b1,
            self.task_start_w2,
            self.task_start_b2,
            self.anchor_w1,
            self.anchor_b1,
            self.anchor_w2,
            self.anchor_b2,
            self._prev_w1,
            self._prev_b1,
            self._prev_w2,
            self._prev_b2,
        )
