"""Shared ContinualLearner base class and Numba-accelerated MLP continual learning kernels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from memcortex._numba import njit
from memcortex.encoder import validate_feature_batch
from memcortex.model import _validate_labels


@njit(cache=True)
def mlp_forward_logits_njit(
    x: NDArray[np.float32],
    w1: NDArray[np.float32],
    b1: NDArray[np.float32],
    w2: NDArray[np.float32],
    b2: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Stateless 2-layer ReLU MLP forward pass producing class logits."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    hidden_dim = w1.shape[1]
    n_classes = w2.shape[1]
    logits = np.empty((batch_size, n_classes), dtype=np.float32)

    for b in range(batch_size):
        h = np.empty(hidden_dim, dtype=np.float32)
        for j in range(hidden_dim):
            acc = b1[j]
            for d in range(input_dim):
                acc += x[b, d] * w1[d, j]
            h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)
        for c in range(n_classes):
            out = b2[c]
            for j in range(hidden_dim):
                out += h[j] * w2[j, c]
            logits[b, c] = out
    return logits


@njit(cache=True)
def mlp_backward_ce_njit(
    x: NDArray[np.float32],
    y: NDArray[np.int64],
    seen_mask: NDArray[np.uint8],
    w1: NDArray[np.float32],
    b1: NDArray[np.float32],
    w2: NDArray[np.float32],
    b2: NDArray[np.float32],
    dw1: NDArray[np.float32],
    db1: NDArray[np.float32],
    dw2: NDArray[np.float32],
    db2: NDArray[np.float32],
    loss_weight: float,
) -> None:
    """Accumulate scaled cross-entropy gradients into ``(dw1, db1, dw2, db2)``."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    hidden_dim = w1.shape[1]
    n_classes = w2.shape[1]
    scale = np.float32(loss_weight / float(max(1, batch_size)))

    h = np.empty(hidden_dim, dtype=np.float32)
    logits = np.empty(n_classes, dtype=np.float32)
    probs = np.empty(n_classes, dtype=np.float32)
    d_logits = np.empty(n_classes, dtype=np.float32)

    for b in range(batch_size):
        for j in range(hidden_dim):
            acc = b1[j]
            for d in range(input_dim):
                acc += x[b, d] * w1[d, j]
            h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)

        max_l = np.float32(-1e30)
        for c in range(n_classes):
            out = b2[c]
            for j in range(hidden_dim):
                out += h[j] * w2[j, c]
            logits[c] = out
            if seen_mask[c] > 0 and out > max_l:
                max_l = out

        sum_exp = np.float32(0.0)
        for c in range(n_classes):
            if seen_mask[c] > 0:
                p = np.exp(logits[c] - max_l)
                probs[c] = p
                sum_exp += p
            else:
                probs[c] = np.float32(0.0)

        inv_sum = np.float32(1.0) / max(sum_exp, np.float32(1e-12))
        tgt = y[b]
        for c in range(n_classes):
            if seen_mask[c] > 0:
                target_ind = np.float32(1.0) if c == tgt else np.float32(0.0)
                d_l = (probs[c] * inv_sum - target_ind) * scale
            else:
                d_l = np.float32(0.0)
            d_logits[c] = d_l
            db2[c] += d_l

        for j in range(hidden_dim):
            hj = h[j]
            dh = np.float32(0.0)
            for c in range(n_classes):
                d_l = d_logits[c]
                if d_l != np.float32(0.0):
                    dw2[j, c] += hj * d_l
                    dh += w2[j, c] * d_l
            if hj > np.float32(0.0):
                db1[j] += dh
                for d in range(input_dim):
                    xv = x[b, d]
                    if xv != np.float32(0.0):
                        dw1[d, j] += xv * dh


@njit(cache=True)
def mlp_backward_mse_logits_njit(
    x: NDArray[np.float32],
    target_logits: NDArray[np.float32],
    w1: NDArray[np.float32],
    b1: NDArray[np.float32],
    w2: NDArray[np.float32],
    b2: NDArray[np.float32],
    dw1: NDArray[np.float32],
    db1: NDArray[np.float32],
    dw2: NDArray[np.float32],
    db2: NDArray[np.float32],
    alpha: float,
) -> None:
    """Accumulate dark-replay MSE logit distillation gradients for DER++."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    hidden_dim = w1.shape[1]
    n_classes = w2.shape[1]
    scale = np.float32((2.0 * alpha) / float(max(1, batch_size * n_classes)))

    h = np.empty(hidden_dim, dtype=np.float32)
    d_logits = np.empty(n_classes, dtype=np.float32)

    for b in range(batch_size):
        for j in range(hidden_dim):
            acc = b1[j]
            for d in range(input_dim):
                acc += x[b, d] * w1[d, j]
            h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)

        for c in range(n_classes):
            out = b2[c]
            for j in range(hidden_dim):
                out += h[j] * w2[j, c]
            d_l = (out - target_logits[b, c]) * scale
            d_logits[c] = d_l
            db2[c] += d_l

        for j in range(hidden_dim):
            hj = h[j]
            dh = np.float32(0.0)
            for c in range(n_classes):
                d_l = d_logits[c]
                dw2[j, c] += hj * d_l
                dh += w2[j, c] * d_l
            if hj > np.float32(0.0):
                db1[j] += dh
                for d in range(input_dim):
                    xv = x[b, d]
                    if xv != np.float32(0.0):
                        dw1[d, j] += xv * dh


@njit(cache=True)
def mlp_backward_kd_njit(
    x: NDArray[np.float32],
    teacher_logits: NDArray[np.float32],
    old_mask: NDArray[np.uint8],
    w1: NDArray[np.float32],
    b1: NDArray[np.float32],
    w2: NDArray[np.float32],
    b2: NDArray[np.float32],
    dw1: NDArray[np.float32],
    db1: NDArray[np.float32],
    dw2: NDArray[np.float32],
    db2: NDArray[np.float32],
    temperature: float,
    distill_weight: float,
) -> None:
    """Accumulate LwF KL-divergence distillation gradients on ``old_mask`` classes."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    hidden_dim = w1.shape[1]
    n_classes = w2.shape[1]
    inv_t = np.float32(1.0 / temperature)
    scale = np.float32((distill_weight * temperature) / float(max(1, batch_size)))

    h = np.empty(hidden_dim, dtype=np.float32)
    s_logits = np.empty(n_classes, dtype=np.float32)
    p_stud = np.empty(n_classes, dtype=np.float32)
    p_teach = np.empty(n_classes, dtype=np.float32)
    d_logits = np.empty(n_classes, dtype=np.float32)

    for b in range(batch_size):
        for j in range(hidden_dim):
            acc = b1[j]
            for d in range(input_dim):
                acc += x[b, d] * w1[d, j]
            h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)

        max_s = np.float32(-1e30)
        max_t = np.float32(-1e30)
        for c in range(n_classes):
            out = b2[c]
            for j in range(hidden_dim):
                out += h[j] * w2[j, c]
            s_logits[c] = out
            if old_mask[c] > 0:
                sv = out * inv_t
                tv = teacher_logits[b, c] * inv_t
                if sv > max_s:
                    max_s = sv
                if tv > max_t:
                    max_t = tv

        sum_s = np.float32(0.0)
        sum_t = np.float32(0.0)
        for c in range(n_classes):
            if old_mask[c] > 0:
                ps = np.exp(s_logits[c] * inv_t - max_s)
                pt = np.exp(teacher_logits[b, c] * inv_t - max_t)
                p_stud[c] = ps
                p_teach[c] = pt
                sum_s += ps
                sum_t += pt
            else:
                p_stud[c] = np.float32(0.0)
                p_teach[c] = np.float32(0.0)

        inv_ss = np.float32(1.0) / max(sum_s, np.float32(1e-12))
        inv_st = np.float32(1.0) / max(sum_t, np.float32(1e-12))
        for c in range(n_classes):
            if old_mask[c] > 0:
                d_l = (p_stud[c] * inv_ss - p_teach[c] * inv_st) * scale
            else:
                d_l = np.float32(0.0)
            d_logits[c] = d_l
            db2[c] += d_l

        for j in range(hidden_dim):
            hj = h[j]
            dh = np.float32(0.0)
            for c in range(n_classes):
                d_l = d_logits[c]
                if d_l != np.float32(0.0):
                    dw2[j, c] += hj * d_l
                    dh += w2[j, c] * d_l
            if hj > np.float32(0.0):
                db1[j] += dh
                for d in range(input_dim):
                    xv = x[b, d]
                    if xv != np.float32(0.0):
                        dw1[d, j] += xv * dh


@njit(cache=True)
def mlp_fisher_diag_njit(
    x: NDArray[np.float32],
    y: NDArray[np.int64],
    seen_mask: NDArray[np.uint8],
    w1: NDArray[np.float32],
    b1: NDArray[np.float32],
    w2: NDArray[np.float32],
    b2: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Estimate empirical diagonal Fisher information across sample gradients."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    hidden_dim = w1.shape[1]
    n_classes = w2.shape[1]

    f_w1 = np.zeros_like(w1)
    f_b1 = np.zeros_like(b1)
    f_w2 = np.zeros_like(w2)
    f_b2 = np.zeros_like(b2)

    h = np.empty(hidden_dim, dtype=np.float32)
    logits = np.empty(n_classes, dtype=np.float32)
    probs = np.empty(n_classes, dtype=np.float32)
    d_logits = np.empty(n_classes, dtype=np.float32)

    for b in range(batch_size):
        for j in range(hidden_dim):
            acc = b1[j]
            for d in range(input_dim):
                acc += x[b, d] * w1[d, j]
            h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)

        max_l = np.float32(-1e30)
        for c in range(n_classes):
            out = b2[c]
            for j in range(hidden_dim):
                out += h[j] * w2[j, c]
            logits[c] = out
            if seen_mask[c] > 0 and out > max_l:
                max_l = out

        sum_exp = np.float32(0.0)
        for c in range(n_classes):
            if seen_mask[c] > 0:
                p = np.exp(logits[c] - max_l)
                probs[c] = p
                sum_exp += p
            else:
                probs[c] = np.float32(0.0)

        inv_sum = np.float32(1.0) / max(sum_exp, np.float32(1e-12))
        tgt = y[b]
        for c in range(n_classes):
            if seen_mask[c] > 0:
                d_l = probs[c] * inv_sum - (np.float32(1.0) if c == tgt else np.float32(0.0))
            else:
                d_l = np.float32(0.0)
            d_logits[c] = d_l
            f_b2[c] += d_l * d_l

        for j in range(hidden_dim):
            hj = h[j]
            dh = np.float32(0.0)
            for c in range(n_classes):
                d_l = d_logits[c]
                if d_l != np.float32(0.0):
                    g2 = hj * d_l
                    f_w2[j, c] += g2 * g2
                    dh += w2[j, c] * d_l
            if hj > np.float32(0.0):
                f_b1[j] += dh * dh
                for d in range(input_dim):
                    xv = x[b, d]
                    if xv != np.float32(0.0):
                        g1 = xv * dh
                        f_w1[d, j] += g1 * g1

    inv_n = np.float32(1.0 / float(max(1, batch_size)))
    f_w1 *= inv_n
    f_b1 *= inv_n
    f_w2 *= inv_n
    f_b2 *= inv_n
    return f_w1, f_b1, f_w2, f_b2


@njit(cache=True)
def sgd_momentum_update_njit(
    w: NDArray[np.float32],
    dw: NDArray[np.float32],
    vel: NDArray[np.float32],
    lr: float,
    momentum: float,
    l2: float,
) -> None:
    """In-place SGD + momentum + L2 update for 1D or 2D parameter arrays."""
    lr_f = np.float32(lr)
    mom_f = np.float32(momentum)
    l2_f = np.float32(l2)
    flat_w = w.ravel()
    flat_dw = dw.ravel()
    flat_v = vel.ravel()
    for i in range(flat_w.shape[0]):
        g = flat_dw[i] + l2_f * flat_w[i]
        v = mom_f * flat_v[i] + g
        flat_v[i] = v
        flat_w[i] -= lr_f * v


class ContinualLearner(ABC):
    """Shared API contract across MemCortex and all continual learning baselines."""

    @abstractmethod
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

    @abstractmethod
    def partial_fit(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Perform a single lightweight online update for streaming evaluation."""

    @abstractmethod
    def predict_proba(self, x: ArrayLike) -> NDArray[np.float32]:
        """Predict task-agnostic class probabilities without mutating state."""

    @abstractmethod
    def predict(self, x: ArrayLike) -> NDArray[np.int64]:
        """Predict task-agnostic class indices without mutating state."""

    @abstractmethod
    def evaluate(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Statelessly evaluate accuracy, per-class accuracy, memory, and ops."""

    @abstractmethod
    def resident_bytes(self) -> dict[str, Any]:
        """Return exact ``.nbytes`` across all resident NumPy arrays."""

    @abstractmethod
    def active_synaptic_ops_per_image(self) -> dict[str, int | float]:
        """Return per-image synaptic multiply-accumulate counts (stateless)."""


class MLPContinualLearner(ContinualLearner):
    """Pure NumPy/Numba 2-layer ReLU MLP base class shared by continual baselines."""

    def __init__(
        self,
        input_dim: int = 784,
        n_classes: int = 10,
        hidden_dim: int = 256,
        lr: float = 0.08,
        momentum: float = 0.85,
        l2: float = 1e-4,
        epochs: int = 3,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        if input_dim < 1 or n_classes < 2 or hidden_dim < 1:
            raise ValueError("input_dim >= 1, n_classes >= 2, and hidden_dim >= 1 required")
        self.input_dim = int(input_dim)
        self.n_classes = int(n_classes)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.l2 = float(l2)
        self.default_epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)

        scale1 = np.float32(np.sqrt(2.0 / float(input_dim)))
        scale2 = np.float32(np.sqrt(2.0 / float(hidden_dim)))
        self.w1 = (self._rng.standard_normal((input_dim, hidden_dim)) * scale1).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (self._rng.standard_normal((hidden_dim, n_classes)) * scale2).astype(np.float32)
        self.b2 = np.zeros(n_classes, dtype=np.float32)

        self.vw1 = np.zeros_like(self.w1)
        self.vb1 = np.zeros_like(self.b1)
        self.vw2 = np.zeros_like(self.w2)
        self.vb2 = np.zeros_like(self.b2)

        self.seen_mask = np.zeros(n_classes, dtype=np.uint8)
        self.tasks_fitted = 0

    def _param_tuples(
        self,
    ) -> list[tuple[NDArray[np.float32], NDArray[np.float32]]]:
        return [
            (self.w1, self.vw1),
            (self.b1, self.vb1),
            (self.w2, self.vw2),
            (self.b2, self.vb2),
        ]

    def _zero_grads(
        self,
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        return (
            np.zeros_like(self.w1),
            np.zeros_like(self.b1),
            np.zeros_like(self.w2),
            np.zeros_like(self.b2),
        )

    def _apply_grads(
        self,
        dw1: NDArray[np.float32],
        db1: NDArray[np.float32],
        dw2: NDArray[np.float32],
        db2: NDArray[np.float32],
        lr: float,
    ) -> None:
        grads = (dw1, db1, dw2, db2)
        for (param, vel), g in zip(self._param_tuples(), grads, strict=True):
            sgd_momentum_update_njit(param, g, vel, lr, self.momentum, self.l2)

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
        return dw1, db1, dw2, db2

    def _before_task(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> None:
        del x, y

    def _after_batch(self, x_batch: NDArray[np.float32], y_batch: NDArray[np.int64]) -> None:
        del x_batch, y_batch

    def _after_task(
        self,
        x: NDArray[np.float32],
        y: NDArray[np.int64],
        *,
        consolidate: bool,
    ) -> None:
        del x, y, consolidate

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
        del task_id, replay_steps
        x_f32 = validate_feature_batch(x, self.input_dim)
        y_arr = _validate_labels(y, x_f32.shape[0], self.n_classes)
        self._before_task(x_f32, y_arr)

        for cls in np.unique(y_arr):
            self.seen_mask[int(cls)] = 1

        n_samples = int(x_f32.shape[0])
        n_epochs = self.default_epochs if epochs is None else max(1, int(epochs))

        for ep in range(n_epochs):
            lr_ep = self.lr * (0.85**ep)
            perm = self._rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                b = perm[start : start + self.batch_size]
                xb = np.ascontiguousarray(x_f32[b], dtype=np.float32)
                yb = np.ascontiguousarray(y_arr[b], dtype=np.int64)
                dw1, db1, dw2, db2 = self._compute_batch_grads(xb, yb)
                self._apply_grads(dw1, db1, dw2, db2, lr=lr_ep)
                self._after_batch(xb, yb)

        self._after_task(x_f32, y_arr, consolidate=consolidate)
        self.tasks_fitted += 1
        return {
            "samples": n_samples,
            "tasks_fitted": self.tasks_fitted,
            "resident_bytes": self.resident_bytes(),
        }

    def partial_fit(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        return self.fit_task(x, y, epochs=1, consolidate=True)

    def predict_proba(self, x: ArrayLike) -> NDArray[np.float32]:
        x_f32 = validate_feature_batch(x, self.input_dim)
        if not np.any(self.seen_mask > 0):
            return np.full(
                (x_f32.shape[0], self.n_classes),
                np.float32(1.0 / float(self.n_classes)),
                dtype=np.float32,
            )
        logits = mlp_forward_logits_njit(x_f32, self.w1, self.b1, self.w2, self.b2)
        unseen = self.seen_mask == 0
        logits[:, unseen] = np.float32(-1e9)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs[:, unseen] = np.float32(0.0)
        denom = np.maximum(probs.sum(axis=1, keepdims=True), np.float32(1e-12))
        return np.asarray(probs / denom, dtype=np.float32)

    def predict(self, x: ArrayLike) -> NDArray[np.int64]:
        probs = self.predict_proba(x)
        return np.asarray(np.argmax(probs, axis=1), dtype=np.int64)

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        x_f32 = validate_feature_batch(x, self.input_dim)
        y_arr = _validate_labels(y, x_f32.shape[0], self.n_classes)
        preds = self.predict(x_f32)
        correct = preds == y_arr
        accuracy = float(correct.mean())

        per_class: dict[int, float] = {}
        for cls in np.unique(y_arr):
            c = int(cls)
            mask = y_arr == c
            per_class[c] = float(correct[mask].mean())

        return {
            "accuracy": accuracy,
            "accuracy_pct": accuracy * 100.0,
            "n_samples": int(y_arr.shape[0]),
            "per_class_accuracy": per_class,
            "resident_bytes": self.resident_bytes(),
            "ops_per_image": self.active_synaptic_ops_per_image(),
        }

    def active_synaptic_ops_per_image(self) -> dict[str, int | float]:
        dense_ops = self.input_dim * self.hidden_dim + self.hidden_dim * self.n_classes
        return {
            "encoder_ops": 0,
            "slow_readout_ops": dense_ops,
            "episodic_word_ops": 0,
            "total_synaptic_ops": dense_ops,
            "dense_equivalent_ops": dense_ops,
            "ops_compression_ratio": 1.0,
        }

    def _model_param_bytes(self) -> int:
        return int(
            self.w1.nbytes
            + self.b1.nbytes
            + self.w2.nbytes
            + self.b2.nbytes
            + self.vw1.nbytes
            + self.vb1.nbytes
            + self.vw2.nbytes
            + self.vb2.nbytes
            + self.seen_mask.nbytes
        )

    def _extra_slow_bytes(self) -> int:
        return 0

    def _episodic_bytes(self) -> int:
        return 0

    def resident_bytes(self) -> dict[str, Any]:
        slow_bytes = self._model_param_bytes() + self._extra_slow_bytes()
        ep_bytes = self._episodic_bytes()
        total = slow_bytes + ep_bytes
        return {
            "encoder_bytes": 0,
            "episodic_bytes": ep_bytes,
            "slow_bytes": slow_bytes,
            "total_bytes": total,
            "total_mb": float(total) / 1_000_000.0,
        }
