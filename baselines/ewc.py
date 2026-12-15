"""Online Elastic Weight Consolidation (EWC) continual learning baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baselines.base import MLPContinualLearner, _sum_nbytes, mlp_fisher_diag_njit
from memcortex.config import _require_float, _require_int


class OnlineEWC(MLPContinualLearner):
    """Online EWC with running diagonal Fisher accumulation and anchor penalty."""

    def __init__(
        self,
        *args: Any,
        ewc_lambda: float = 10.0,
        fisher_decay: float = 0.85,
        fisher_samples: int = 512,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.ewc_lambda = _require_float("ewc_lambda", ewc_lambda, min_value=0.0)
        self.fisher_decay = _require_float(
            "fisher_decay", fisher_decay, min_value=0.0, inclusive_min=False, max_value=1.0
        )
        self.fisher_samples = _require_int("fisher_samples", fisher_samples, min_value=1)

        self.f_w1 = np.zeros_like(self.w1)
        self.f_b1 = np.zeros_like(self.b1)
        self.f_w2 = np.zeros_like(self.w2)
        self.f_b2 = np.zeros_like(self.b2)

        self.a_w1 = np.zeros_like(self.w1)
        self.a_b1 = np.zeros_like(self.b1)
        self.a_w2 = np.zeros_like(self.w2)
        self.a_b2 = np.zeros_like(self.b2)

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
        if self.tasks_fitted > 0:
            lam = np.float32(self.ewc_lambda)
            dw1 += lam * self.f_w1 * (self.w1 - self.a_w1)
            db1 += lam * self.f_b1 * (self.b1 - self.a_b1)
            dw2 += lam * self.f_w2 * (self.w2 - self.a_w2)
            db2 += lam * self.f_b2 * (self.b2 - self.a_b2)
        return dw1, db1, dw2, db2

    def _after_task(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        *,
        consolidate: bool,
    ) -> None:
        if not consolidate or x.shape[0] == 0:
            return
        n_pick = min(self.fisher_samples, int(x.shape[0]))
        idx = self._rng.choice(x.shape[0], size=n_pick, replace=False)
        x_sub = np.ascontiguousarray(x[idx], dtype=np.float32)
        y_sub = np.ascontiguousarray(y[idx], dtype=np.int64)
        fw1, fb1, fw2, fb2 = mlp_fisher_diag_njit(
            x_sub,
            y_sub,
            self.seen_mask,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
        )
        gamma = np.float32(self.fisher_decay)
        self.f_w1 = np.minimum(np.float32(0.5), gamma * self.f_w1 + fw1)
        self.f_b1 = np.minimum(np.float32(0.5), gamma * self.f_b1 + fb1)
        self.f_w2 = np.minimum(np.float32(0.5), gamma * self.f_w2 + fw2)
        self.f_b2 = np.minimum(np.float32(0.5), gamma * self.f_b2 + fb2)

        np.copyto(self.a_w1, self.w1)
        np.copyto(self.a_b1, self.b1)
        np.copyto(self.a_w2, self.w2)
        np.copyto(self.a_b2, self.b2)

    def _extra_slow_bytes(self) -> int:
        return _sum_nbytes(
            self.f_w1,
            self.f_b1,
            self.f_w2,
            self.f_b2,
            self.a_w1,
            self.a_b1,
            self.a_w2,
            self.a_b2,
        )
