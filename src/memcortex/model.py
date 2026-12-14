"""Stateless dual-pathway continual learner with episodic and neocortical readouts."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import prange
from numpy.typing import ArrayLike, NDArray

from memcortex._numba import njit
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, RESIDENT_HARD_LIMIT_BYTES, Config
from memcortex.encoder import EncodedSDR, KWTASparseEncoder, validate_feature_batch


@njit(cache=True)
def _popcount64(x: np.uint64) -> int:
    """SWAR 64-bit population count with zero heap allocations."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _find_best_match_in_slots(
    pat: NDArray[np.uint64],
    ep_patterns: NDArray[np.uint64],
    slots: NDArray[np.intp],
) -> tuple[int, int]:
    """Return index into ``slots`` and raw bit overlap of closest stored prototype."""
    best_ov = -1
    best_pos = 0
    n_words = pat.shape[0]
    for i in range(slots.shape[0]):
        s = slots[i]
        ov = 0
        for w in range(n_words):
            ov += _popcount64(pat[w] & ep_patterns[s, w])
        if ov > best_ov:
            best_ov = ov
            best_pos = i
    return best_pos, best_ov


@njit(parallel=True, cache=True)
def _episodic_similarity_batch(
    query_packed: NDArray[np.uint64],
    ep_patterns: NDArray[np.uint64],
    k_active: int,
) -> NDArray[np.float32]:
    """Compute normalized bit-overlap similarity against occupied episodic prototypes."""
    batch_size = query_packed.shape[0]
    n_mem = ep_patterns.shape[0]
    n_words = ep_patterns.shape[1]
    sims = np.zeros((batch_size, n_mem), dtype=np.float32)
    inv_k = np.float32(1.0 / float(k_active))
    for b in prange(batch_size):
        for m in range(n_mem):
            ov = 0
            for w in range(n_words):
                ov += _popcount64(query_packed[b, w] & ep_patterns[m, w])
            sims[b, m] = np.float32(ov) * inv_k
    return sims


@njit(cache=True)
def _unpack_batch_njit(
    packed: NDArray[np.uint64],
    k_active: int,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Unpack bit-packed episodic SDRs back into sparse indices and uniform unit-norm values."""
    batch_size = packed.shape[0]
    n_words = packed.shape[1]
    out_idx = np.empty((batch_size, k_active), dtype=np.int32)
    unit_val = np.float32(1.0 / np.sqrt(float(k_active)))
    out_val = np.full((batch_size, k_active), unit_val, dtype=np.float32)
    for b in range(batch_size):
        cnt = 0
        for w in range(n_words):
            word = packed[b, w]
            if word == np.uint64(0):
                continue
            base = w << 6
            for bit in range(64):
                if (word & (np.uint64(1) << np.uint64(bit))) != np.uint64(0):
                    if cnt < k_active:
                        out_idx[b, cnt] = base + bit
                        cnt += 1
        while cnt < k_active:
            out_idx[b, cnt] = 0
            out_val[b, cnt] = np.float32(0.0)
            cnt += 1
    return out_idx, out_val


@njit(cache=True)
def _sgd_step_sparse_njit(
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
) -> None:
    """Sparse active-row update on the slow neocortical readout with metaplastic pull."""
    batch_size = active_idx.shape[0]
    k_active = active_idx.shape[1]
    n_classes = w_slow.shape[1]
    inv_b = np.float32(1.0 / float(batch_size))
    lr_f = np.float32(lr)
    l2_f = np.float32(l2)
    meta_f = np.float32(meta_strength)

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
        for c in range(n_classes):
            if seen_mask[c] > 0:
                grad = probs[c] * inv_sum - (np.float32(1.0) if c == tgt else np.float32(0.0))
                g_scaled = grad * inv_b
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
def _slow_logits_njit(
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


def _validate_labels(y: ArrayLike, expected_len: int, n_classes: int) -> NDArray[np.int64]:
    """Validate 1D integer class labels."""
    arr = np.asarray(y)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer class labels, got dtype {arr.dtype!r}")
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D label array, got {arr.ndim}D shape {arr.shape}")
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"Label count ({arr.shape[0]}) does not match sample count ({expected_len})"
        )
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.size > 0 and (int(out.min()) < 0 or int(out.max()) >= n_classes):
        raise ValueError(f"Labels must be in [0, {n_classes}), got [{out.min()}, {out.max()}]")
    return out


class DualPathwayModel:
    """Dual-pathway continual learner with bit-packed episodic and metaplastic slow readouts."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self.encoder = KWTASparseEncoder(config)

        # Slow neocortical readout + metaplastic consolidation buffers
        self.w_slow = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.b_slow = np.zeros(config.n_classes, dtype=np.float32)
        self.w_anchor = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.b_anchor = np.zeros(config.n_classes, dtype=np.float32)
        self.omega = np.zeros((config.sdr_dim, config.n_classes), dtype=np.float32)
        self.omega_b = np.zeros(config.n_classes, dtype=np.float32)
        self.seen_mask = np.zeros(config.n_classes, dtype=np.uint8)
        self.class_seen_total = np.zeros(config.n_classes, dtype=np.int64)

        # Fast bit-packed episodic memory store (strictly <= 65,536 bytes)
        cap = config.episodic_capacity
        n_words = self.encoder.n_words
        self.ep_patterns = np.zeros((cap, n_words), dtype=np.uint64)
        self.ep_labels = np.full(cap, -1, dtype=np.int16)
        self.ep_counts = np.zeros(cap, dtype=np.float32)
        self.ep_valid = np.zeros(cap, dtype=np.uint8)

        # Training-only cumulative telemetry (never modified during predict/evaluate)
        self.train_ops_stats: dict[str, int] = {
            "samples_trained": 0,
            "tasks_fitted": 0,
            "wake_synaptic_ops": 0,
            "replay_synaptic_ops": 0,
        }

        self._assert_memory_budgets()

    @classmethod
    def from_config(cls, config: Config) -> DualPathwayModel:
        """Instantiate a :class:`DualPathwayModel` from a validated :class:`Config`."""
        return cls(config)

    def _assert_memory_budgets(self) -> None:
        footprint = self.resident_bytes()
        ep_bytes = int(footprint["episodic_bytes"])
        total_bytes = int(footprint["total_bytes"])
        if ep_bytes > self.config.episodic_max_bytes or ep_bytes > EPISODIC_HARD_LIMIT_BYTES:
            raise ValueError(
                f"Episodic store footprint {ep_bytes} B exceeds limit "
                f"{min(self.config.episodic_max_bytes, EPISODIC_HARD_LIMIT_BYTES)} B"
            )
        if total_bytes >= RESIDENT_HARD_LIMIT_BYTES or total_bytes > self.config.max_resident_bytes:
            raise ValueError(
                f"Total resident array payload {total_bytes} B exceeds budget "
                f"(config limit {self.config.max_resident_bytes} B, "
                f"hard cap < {RESIDENT_HARD_LIMIT_BYTES} B)"
            )

    @property
    def episodic_occupied(self) -> int:
        """Number of currently occupied prototype slots in the episodic store."""
        return int(self.ep_valid.sum())

    def resident_bytes(self) -> dict[str, Any]:
        """Return exact ``.nbytes`` across every resident NumPy array, broken down by component."""
        enc = self.encoder.resident_bytes()
        ep_detail = {
            "patterns": int(self.ep_patterns.nbytes),
            "labels": int(self.ep_labels.nbytes),
            "counts": int(self.ep_counts.nbytes),
            "valid": int(self.ep_valid.nbytes),
        }
        ep_total = sum(ep_detail.values())

        slow_detail = {
            "weights": int(self.w_slow.nbytes),
            "bias": int(self.b_slow.nbytes),
            "anchor_weights": int(self.w_anchor.nbytes),
            "anchor_bias": int(self.b_anchor.nbytes),
            "importance": int(self.omega.nbytes),
            "bias_importance": int(self.omega_b.nbytes),
            "seen_mask": int(self.seen_mask.nbytes),
            "class_seen_total": int(self.class_seen_total.nbytes),
        }
        slow_total = sum(slow_detail.values())

        enc_total = int(enc["total_bytes"])
        total_bytes = enc_total + ep_total + slow_total
        return {
            "encoder": enc,
            "episodic": {**ep_detail, "total_bytes": ep_total},
            "slow_neocortical": {**slow_detail, "total_bytes": slow_total},
            "encoder_bytes": enc_total,
            "episodic_bytes": ep_total,
            "slow_bytes": slow_total,
            "total_bytes": total_bytes,
            "total_mb": float(total_bytes) / 1_000_000.0,
        }

    def active_synaptic_ops_per_image(self) -> dict[str, int | float]:
        """Compute exact sparse active synaptic operations per inferred image (stateless)."""
        encoder_ops = self.encoder.synaptic_ops_per_sample()
        slow_readout_ops = self.config.k_active * self.config.n_classes
        episodic_word_ops = self.episodic_occupied * self.encoder.n_words
        total_synaptic_ops = encoder_ops + slow_readout_ops
        dense_equiv = (
            self.config.input_dim * self.config.sdr_dim
            + self.config.sdr_dim * self.config.n_classes
        )
        return {
            "encoder_ops": encoder_ops,
            "slow_readout_ops": slow_readout_ops,
            "episodic_word_ops": episodic_word_ops,
            "total_synaptic_ops": total_synaptic_ops,
            "dense_equivalent_ops": dense_equiv,
            "ops_compression_ratio": float(dense_equiv) / float(max(1, total_synaptic_ops)),
        }

    def _pack_indices(self, top_indices: NDArray[np.intp]) -> NDArray[np.uint64]:
        pat = np.zeros(self.encoder.n_words, dtype=np.uint64)
        for idx in top_indices:
            val = int(idx)
            pat[val >> 6] |= np.uint64(1) << np.uint64(val & 63)
        return pat

    def _rebalance_class_quotas(self, quota: int) -> None:
        for c in range(self.config.n_classes):
            c_slots = np.flatnonzero((self.ep_valid == 1) & (self.ep_labels == c))
            while c_slots.size > quota:
                vic_pos = int(np.argmin(self.ep_counts[c_slots]))
                vic = int(c_slots[vic_pos])
                self.ep_valid[vic] = 0
                self.ep_labels[vic] = -1
                self.ep_counts[vic] = np.float32(0.0)
                c_slots = np.flatnonzero((self.ep_valid == 1) & (self.ep_labels == c))

    def _insert_episodic(
        self,
        active_idx: NDArray[np.int32],
        packed: NDArray[np.uint64],
        y: NDArray[np.int64],
    ) -> None:
        for cls in np.unique(y):
            self.seen_mask[int(cls)] = 1
        n_seen = max(1, int(self.seen_mask.sum()))
        quota = max(1, self.config.episodic_capacity // n_seen)
        self._rebalance_class_quotas(quota)

        k_active = self.config.k_active
        sdr_dim = self.config.sdr_dim
        limit = self.config.episodic_insert_limit

        for cls in np.unique(y):
            c = int(cls)
            mask = y == c
            c_idx = active_idx[mask]
            c_packed = packed[mask]
            self.class_seen_total[c] += int(c_idx.shape[0])

            freq = np.bincount(c_idx.ravel(), minlength=sdr_dim)
            cent_top = np.argpartition(freq, sdr_dim - k_active)[sdr_dim - k_active :]
            cent_pat = self._pack_indices(cent_top)

            n_exemplars = min(int(c_packed.shape[0]), limit)
            candidates = [cent_pat] + [c_packed[i] for i in range(n_exemplars)]
            for cand_i, pat in enumerate(candidates):
                c_slots = np.flatnonzero((self.ep_valid == 1) & (self.ep_labels == c))
                if cand_i > 0 and c_slots.size > 0:
                    best_pos, best_ov = _find_best_match_in_slots(pat, self.ep_patterns, c_slots)
                    if (float(best_ov) / float(k_active)) >= self.config.episodic_merge_threshold:
                        self.ep_counts[c_slots[best_pos]] += np.float32(1.0)
                        continue

                empty_slots = np.flatnonzero(self.ep_valid == 0)
                if empty_slots.size > 0 and c_slots.size < quota:
                    slot = int(empty_slots[0])
                    self.ep_patterns[slot] = pat
                    self.ep_labels[slot] = c
                    self.ep_counts[slot] = np.float32(50.0 if cand_i == 0 else 1.0)
                    self.ep_valid[slot] = 1
                elif cand_i > 0 and c_slots.size > 0:
                    non_cent = c_slots[self.ep_counts[c_slots] < 25.0]
                    if non_cent.size > 0 and self._rng.random() < (
                        float(c_slots.size) / float(max(1, int(self.class_seen_total[c])))
                    ):
                        vic = int(non_cent[int(np.argmin(self.ep_counts[non_cent]))])
                        self.ep_patterns[vic] = pat
                        self.ep_labels[vic] = c
                        self.ep_counts[vic] = np.float32(1.0)

    def _sample_replay(
        self,
        batch_size: int,
        only_classes: set[int] | None = None,
    ) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.int64]] | None:
        valid_idx = np.flatnonzero(self.ep_valid == 1)
        if valid_idx.size == 0:
            return None
        present_cls = np.unique(self.ep_labels[valid_idx])
        if only_classes is not None:
            present_cls = np.array(
                [int(c) for c in present_cls if int(c) in only_classes],
                dtype=np.int16,
            )
        if present_cls.size == 0:
            return None

        chosen: list[NDArray[np.intp]] = []
        per_cls = max(1, batch_size // int(present_cls.size))
        for c in present_cls:
            c_idx = valid_idx[self.ep_labels[valid_idx] == c]
            pick = self._rng.choice(c_idx, size=per_cls, replace=(c_idx.size < per_cls))
            chosen.append(pick)
        all_pick = np.concatenate(chosen)
        if all_pick.size > batch_size:
            all_pick = self._rng.choice(all_pick, size=batch_size, replace=False)

        packed = self.ep_patterns[all_pick]
        labels = self.ep_labels[all_pick].astype(np.int64)
        idx, val = _unpack_batch_njit(packed, self.config.k_active)
        return idx, val, labels

    def _update_metaplasticity(
        self,
        idx_all: NDArray[np.int32],
        y: NDArray[np.int64],
        task_classes: set[int],
    ) -> None:
        sdr_dim = self.config.sdr_dim
        decay = self.config.importance_decay
        for c in task_classes:
            c_idx = idx_all[y == c]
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
                self.omega_b[c] = np.float32(
                    min(1.0, decay * float(self.omega_b[c]) + 0.5)
                )
        for c in range(self.config.n_classes):
            if self.seen_mask[c] > 0:
                self.w_anchor[:, c] = self.w_slow[:, c]
                self.b_anchor[c] = self.b_slow[c]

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
        """Train sequentially on one continual-learning task without retaining raw inputs."""
        del task_id
        x_f32 = validate_feature_batch(x, self.config.input_dim)
        y_arr = _validate_labels(y, x_f32.shape[0], self.config.n_classes)

        encoded: EncodedSDR = self.encoder.encode(x_f32)
        n_samples = encoded.batch_size
        perm_ep = self._rng.permutation(n_samples)
        self._insert_episodic(
            encoded.active_indices[perm_ep],
            encoded.packed_bits[perm_ep],
            y_arr[perm_ep],
        )

        n_epochs = self.config.epochs if epochs is None else max(1, int(epochs))
        n_replay = self.config.replay_steps if replay_steps is None else max(0, int(replay_steps))
        batch_size = self.config.batch_size

        task_classes = {int(c) for c in np.unique(y_arr)}
        old_classes = {
            c
            for c in range(self.config.n_classes)
            if self.seen_mask[c] > 0 and c not in task_classes
        }
        has_old = len(old_classes) > 0

        wake_batches = 0
        replay_samples = 0
        for ep in range(n_epochs):
            lr_ep = self.config.slow_lr * (self.config.slow_lr_decay**ep)
            perm = self._rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                b = perm[start : start + batch_size]
                if has_old:
                    rep_bs = max(batch_size, len(old_classes) * 16)
                    replayed = self._sample_replay(rep_bs, only_classes=old_classes)
                    if replayed is not None:
                        rep_idx, rep_val, rep_y = replayed
                        comb_idx = np.vstack([encoded.active_indices[b], rep_idx])
                        comb_val = np.vstack([encoded.active_values[b], rep_val])
                        comb_y = np.concatenate([y_arr[b], rep_y])
                        replay_samples += int(rep_y.shape[0])
                    else:
                        comb_idx = encoded.active_indices[b]
                        comb_val = encoded.active_values[b]
                        comb_y = y_arr[b]
                else:
                    comb_idx = encoded.active_indices[b]
                    comb_val = encoded.active_values[b]
                    comb_y = y_arr[b]

                _sgd_step_sparse_njit(
                    comb_idx,
                    comb_val,
                    comb_y,
                    self.seen_mask,
                    self.w_slow,
                    self.b_slow,
                    self.w_anchor,
                    self.b_anchor,
                    self.omega,
                    self.omega_b,
                    lr_ep,
                    self.config.slow_l2,
                    self.config.metaplasticity_strength,
                )
                wake_batches += 1

        if consolidate and n_replay > 0:
            n_seen = max(1, int(self.seen_mask.sum()))
            sleep_bs = max(self.config.replay_batch_size, n_seen * 10)
            for _ in range(n_replay):
                replayed = self._sample_replay(sleep_bs)
                if replayed is None:
                    break
                rep_idx, rep_val, rep_y = replayed
                replay_samples += int(rep_y.shape[0])
                _sgd_step_sparse_njit(
                    rep_idx,
                    rep_val,
                    rep_y,
                    self.seen_mask,
                    self.w_slow,
                    self.b_slow,
                    self.w_anchor,
                    self.b_anchor,
                    self.omega,
                    self.omega_b,
                    self.config.slow_lr * 0.35,
                    self.config.slow_l2,
                    self.config.metaplasticity_strength * 0.5,
                )

        if consolidate:
            self._update_metaplasticity(encoded.active_indices, y_arr, task_classes)

        ops_per_img = int(self.active_synaptic_ops_per_image()["total_synaptic_ops"])
        readout_ops = self.config.k_active * self.config.n_classes
        self.train_ops_stats["samples_trained"] += n_samples
        self.train_ops_stats["tasks_fitted"] += 1
        self.train_ops_stats["wake_synaptic_ops"] += n_samples * ops_per_img + (
            max(0, n_epochs - 1) * n_samples * readout_ops
        )
        self.train_ops_stats["replay_synaptic_ops"] += replay_samples * readout_ops

        return {
            "samples": n_samples,
            "wake_batches": wake_batches,
            "replay_samples": replay_samples,
            "episodic_occupied": self.episodic_occupied,
            "resident_bytes": self.resident_bytes(),
        }

    def partial_fit(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Perform a lightweight single-epoch online update for streaming data."""
        return self.fit_task(
            x,
            y,
            epochs=1,
            consolidate=True,
            replay_steps=min(40, self.config.replay_steps),
        )

    def _compute_slow_probabilities(
        self,
        encoded: EncodedSDR,
        unseen_mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        logits = _slow_logits_njit(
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

    def _compute_episodic_probabilities(
        self,
        encoded: EncodedSDR,
        valid_idx: NDArray[np.intp],
        unseen_mask: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        sims = _episodic_similarity_batch(
            encoded.packed_bits,
            self.ep_patterns[valid_idx],
            self.config.k_active,
        )
        ep_labs = self.ep_labels[valid_idx]
        n_samples = encoded.batch_size
        n_classes = self.config.n_classes
        ep_logits = np.full((n_samples, n_classes), -1e9, dtype=np.float32)
        tau = np.float32(self.config.episodic_temperature)

        for c in range(n_classes):
            mask = ep_labs == c
            if np.any(mask):
                c_sims = sims[:, mask]
                top_k = min(self.config.episodic_top_k, int(c_sims.shape[1]))
                top_vals = np.partition(c_sims, c_sims.shape[1] - top_k, axis=1)[:, -top_k:]
                ep_logits[:, c] = top_vals.mean(axis=1) / tau

        shifted = ep_logits - ep_logits.max(axis=1, keepdims=True)
        p_ep = np.exp(shifted)
        p_ep[:, unseen_mask] = np.float32(0.0)
        denom = np.maximum(p_ep.sum(axis=1, keepdims=True), np.float32(1e-12))
        peak_sim = sims.max(axis=1, keepdims=True)
        return (
            np.asarray(p_ep / denom, dtype=np.float32),
            np.asarray(peak_sim, dtype=np.float32),
        )

    def predict_proba(self, x: ArrayLike) -> NDArray[np.float32]:
        """Compute task-agnostic class probabilities without mutating internal state."""
        encoded = self.encoder.encode(x)
        n_samples = encoded.batch_size
        n_classes = self.config.n_classes

        if not np.any(self.seen_mask > 0):
            return np.full(
                (n_samples, n_classes),
                np.float32(1.0 / float(n_classes)),
                dtype=np.float32,
            )

        unseen_mask = self.seen_mask == 0
        p_slow = self._compute_slow_probabilities(encoded, unseen_mask)
        valid_idx = np.flatnonzero(self.ep_valid == 1)
        if valid_idx.size == 0 or self.config.episodic_blend_weight == 0.0:
            return p_slow

        p_ep, peak_sim = self._compute_episodic_probabilities(encoded, valid_idx, unseen_mask)

        sorted_ep = np.sort(p_ep, axis=1)
        ep_margin = (
            sorted_ep[:, -1:] - sorted_ep[:, -2:-1]
            if n_classes >= 2
            else sorted_ep[:, -1:]
        )
        sorted_slow = np.sort(p_slow, axis=1)
        slow_margin = (
            sorted_slow[:, -1:] - sorted_slow[:, -2:-1]
            if n_classes >= 2
            else sorted_slow[:, -1:]
        )

        sim_conf = np.clip(
            (peak_sim - np.float32(self.config.episodic_sim_floor))
            / np.float32(self.config.episodic_sim_scale),
            np.float32(0.0),
            np.float32(1.0),
        )
        conf_ep = sim_conf * (np.float32(0.4) + np.float32(0.6) * ep_margin)
        alpha = np.float32(self.config.episodic_blend_weight) * (
            conf_ep / (conf_ep + slow_margin + np.float32(1e-4))
        )
        blended = (np.float32(1.0) - alpha) * p_slow + alpha * p_ep
        denom = np.maximum(blended.sum(axis=1, keepdims=True), np.float32(1e-12))
        return np.asarray(blended / denom, dtype=np.float32)

    def predict(self, x: ArrayLike) -> NDArray[np.int64]:
        """Predict task-agnostic class indices without mutating internal state."""
        probs = self.predict_proba(x)
        return np.asarray(np.argmax(probs, axis=1), dtype=np.int64)

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Statelessly evaluate accuracy, per-class accuracy, memory, and sparse ops."""
        x_f32 = validate_feature_batch(x, self.config.input_dim)
        y_arr = _validate_labels(y, x_f32.shape[0], self.config.n_classes)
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
