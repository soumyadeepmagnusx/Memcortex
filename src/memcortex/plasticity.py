"""Three-factor Hebbian/STDP plasticity with neuromodulatory metaplasticity."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from memcortex._numba import njit
from memcortex.config import Config
from memcortex.encoder import EncodedSDR


@njit(cache=True)
def three_factor_plasticity_step_njit(
    active_idx: NDArray[np.int32],
    active_val: NDArray[np.float32],
    targets: NDArray[np.int64],
    seen_mask: NDArray[np.uint8],
    w_slow: NDArray[np.float32],
    b_slow: NDArray[np.float32],
    w_anchor: NDArray[np.float32],
    b_anchor: NDArray[np.float32],
    omega: NDArray[np.float32],
    omega_b: NDArray[np.float32],
    lr: float,
    l2: float,
    meta_strength: float,
    neuromod_gain: float,
) -> None:
    """Apply sparse three-factor Hebbian/STDP updates with neuromodulatory metaplasticity.

    Factor 1 (presynaptic): active sparse SDR amplitude ``active_val[b, t]``.
    Factor 2 (postsynaptic contrast): predictive target vs softmax firing ``p_c - 1[c == y]``.
    Factor 3 (neuromodulation + metaplasticity): surprise modulator ``1 + gain * (1 - p_y)``
    and metaplastic elastic pull ``meta_strength * omega * (w - w_anchor)`` shielding old tasks.
    """
    batch_size = active_idx.shape[0]
    k_active = active_idx.shape[1]
    n_classes = w_slow.shape[1]
    inv_b = np.float32(1.0 / float(batch_size))
    lr_f = np.float32(lr)
    l2_f = np.float32(l2)
    meta_f = np.float32(meta_strength)
    mod_gain = np.float32(neuromod_gain)

    logits = np.empty(n_classes, dtype=np.float32)
    probs = np.empty(n_classes, dtype=np.float32)

    for b in range(batch_size):
        for c in range(n_classes):
            s = b_slow[c]
            for t in range(k_active):
                s += w_slow[active_idx[b, t], c] * active_val[b, t]
            logits[c] = s

        max_l = np.float32(-1e30)
        for c in range(n_classes):
            if seen_mask[c] > 0 and logits[c] > max_l:
                max_l = logits[c]

        sum_exp = np.float32(0.0)
        for c in range(n_classes):
            if seen_mask[c] > 0:
                p = np.exp(logits[c] - max_l)
                probs[c] = p
                sum_exp += p
            else:
                probs[c] = np.float32(0.0)

        inv_sum = np.float32(1.0) / sum_exp
        tgt = targets[b]
        p_tgt = probs[tgt] * inv_sum
        neuromod = np.float32(1.0) + mod_gain * (np.float32(1.0) - p_tgt)

        for c in range(n_classes):
            if seen_mask[c] > 0:
                grad = probs[c] * inv_sum - (np.float32(1.0) if c == tgt else np.float32(0.0))
                g_scaled = grad * neuromod * inv_b
                b_val = b_slow[c]
                b_slow[c] = b_val - lr_f * (
                    g_scaled + l2_f * b_val + meta_f * omega_b[c] * (b_val - b_anchor[c])
                )
                for t in range(k_active):
                    r = active_idx[b, t]
                    av = active_val[b, t]
                    w_val = w_slow[r, c]
                    meta_pull = meta_f * omega[r, c] * (w_val - w_anchor[r, c])
                    w_slow[r, c] = w_val - lr_f * (g_scaled * av + l2_f * w_val + meta_pull)


@njit(cache=True)
def slow_logits_njit(
    active_idx: NDArray[np.int32],
    active_val: NDArray[np.float32],
    w_slow: NDArray[np.float32],
    b_slow: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Compute slow neocortical logits via sparse active-index accumulation only."""
    batch_size = active_idx.shape[0]
    k_active = active_idx.shape[1]
    n_classes = w_slow.shape[1]
    out = np.empty((batch_size, n_classes), dtype=np.float32)
    for b in range(batch_size):
        for c in range(n_classes):
            s = b_slow[c]
            for t in range(k_active):
                s += w_slow[active_idx[b, t], c] * active_val[b, t]
            out[b, c] = s
    return out


class MetaplasticConsolidator:
    """Slow neocortical readout governed by three-factor Hebbian/STDP and metaplasticity."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.w_slow = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.b_slow = np.zeros(config.n_classes, dtype=np.float32)
        self.w_anchor = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.b_anchor = np.zeros(config.n_classes, dtype=np.float32)
        self.omega = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.omega_b = np.zeros(config.n_classes, dtype=np.float32)
        self.seen_mask = np.zeros(config.n_classes, dtype=np.uint8)
        self.class_seen_total = np.zeros(config.n_classes, dtype=np.int64)

    def resident_bytes(self) -> dict[str, int]:
        """Exact ``.nbytes`` breakdown of all slow neocortical & metaplasticity buffers."""
        detail = {
            "weights": int(self.w_slow.nbytes),
            "bias": int(self.b_slow.nbytes),
            "anchor_weights": int(self.w_anchor.nbytes),
            "anchor_bias": int(self.b_anchor.nbytes),
            "importance": int(self.omega.nbytes),
            "bias_importance": int(self.omega_b.nbytes),
            "seen_mask": int(self.seen_mask.nbytes),
            "class_seen_total": int(self.class_seen_total.nbytes),
        }
        detail["total_bytes"] = sum(detail.values())
        return detail

    def step(
        self,
        active_idx: NDArray[np.int32],
        active_val: NDArray[np.float32],
        targets: NDArray[np.int64],
        *,
        lr: float,
        meta_scale: float = 1.0,
    ) -> None:
        """Apply one sparse three-factor plastic update step."""
        three_factor_plasticity_step_njit(
            active_idx,
            active_val,
            targets,
            self.seen_mask,
            self.w_slow,
            self.b_slow,
            self.w_anchor,
            self.b_anchor,
            self.omega,
            self.omega_b,
            lr,
            self.config.slow_l2,
            self.config.metaplasticity_strength * meta_scale,
            self.config.neuromod_gain,
        )

    def consolidate_task(
        self,
        active_idx: NDArray[np.int32],
        targets: NDArray[np.int64],
        task_classes: set[int],
    ) -> None:
        """Update per-synapse metaplastic importance ``omega`` and snapshot anchors."""
        sdr_dim = self.config.sdr_dim
        decay = self.config.importance_decay
        for c in task_classes:
            c_idx = active_idx[targets == c]
            if c_idx.shape[0] > 0:
                freq = np.bincount(c_idx.ravel(), minlength=sdr_dim).astype(np.float32) / float(
                    c_idx.shape[0]
                )
                max_f = max(float(freq.max()), 1e-6)
                freq /= np.float32(max_f)
                self.omega[:, c] = np.minimum(
                    np.float32(1.0),
                    np.float32(decay) * self.omega[:, c] + np.float32(decay) * freq,
                )
                self.omega_b[c] = np.float32(min(1.0, decay * float(self.omega_b[c]) + 0.5))

        for c in range(self.config.n_classes):
            if self.seen_mask[c] > 0:
                self.w_anchor[:, c] = self.w_slow[:, c]
                self.b_anchor[c] = self.b_slow[c]

    def predict_probabilities(
        self,
        encoded: EncodedSDR,
        unseen_mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        """Compute stateless slow neocortical softmax probabilities."""
        logits = slow_logits_njit(
            encoded.active_indices,
            encoded.active_values,
            self.w_slow,
            self.b_slow,
        )
        logits[:, unseen_mask] = np.float32(-1e9)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs[:, unseen_mask] = np.float32(0.0)
        denom = np.maximum(probs.sum(axis=1, keepdims=True), np.float32(1e-12))
        return np.asarray(probs / denom, dtype=np.float32)
