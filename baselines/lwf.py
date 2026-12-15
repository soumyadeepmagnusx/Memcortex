"""Learning without Forgetting (LwF) teacher-logit distillation baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baselines.base import (
    MLPContinualLearner,
    _sum_nbytes,
    mlp_backward_kd_njit,
    mlp_forward_logits_njit,
)
from memcortex.config import _require_float


class LwF(MLPContinualLearner):
    """LwF baseline using a frozen pre-task teacher for old-class KL distillation."""

    def __init__(
        self,
        *args: Any,
        distill_temp: float = 2.0,
        distill_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.distill_temp = _require_float(
            "distill_temp", distill_temp, min_value=0.0, inclusive_min=False
        )
        self.distill_weight = _require_float("distill_weight", distill_weight, min_value=0.0)

        self.teacher_w1 = self.w1.copy()
        self.teacher_b1 = self.b1.copy()
        self.teacher_w2 = self.w2.copy()
        self.teacher_b2 = self.b2.copy()
        self.old_mask = np.zeros_like(self.seen_mask)
        self._has_teacher = False

    def _before_task(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> None:
        del x
        cur_classes = {int(c) for c in np.unique(y)}
        np.copyto(self.old_mask, self.seen_mask)
        for c in cur_classes:
            self.old_mask[c] = 0
        self._has_teacher = bool(np.any(self.old_mask > 0))
        if self._has_teacher:
            np.copyto(self.teacher_w1, self.w1)
            np.copyto(self.teacher_b1, self.b1)
            np.copyto(self.teacher_w2, self.w2)
            np.copyto(self.teacher_b2, self.b2)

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
        if self._has_teacher:
            t_logits = mlp_forward_logits_njit(
                x_batch,
                self.teacher_w1,
                self.teacher_b1,
                self.teacher_w2,
                self.teacher_b2,
            )
            mlp_backward_kd_njit(
                x_batch,
                t_logits,
                self.old_mask,
                self.w1,
                self.b1,
                self.w2,
                self.b2,
                dw1,
                db1,
                dw2,
                db2,
                self.distill_temp,
                self.distill_weight,
            )
        return dw1, db1, dw2, db2

    def _extra_slow_bytes(self) -> int:
        return _sum_nbytes(
            self.teacher_w1,
            self.teacher_b1,
            self.teacher_w2,
            self.teacher_b2,
            self.old_mask,
        )
