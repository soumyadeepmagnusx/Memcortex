"""<= 64 KiB bit-packed Kanerva/Hopfield episodic memory with stratified sleep replay."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import prange
from numpy.typing import NDArray

from memcortex._math import masked_softmax
from memcortex._numba import njit
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, Config


@njit(cache=True)
def popcount64(x: np.uint64) -> int:
    """SWAR 64-bit population count with zero heap allocations."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def find_best_match_in_slots(
    pat: NDArray[np.uint64],
    ep_patterns: NDArray[np.uint64],
    slots: NDArray[np.intp],
) -> tuple[int, int]:
    """Return index into ``slots`` and bit overlap of closest stored Kanerva prototype."""
    best_ov = -1
    best_pos = 0
    n_words = pat.shape[0]
    for i in range(slots.shape[0]):
        s = slots[i]
        ov = 0
        for w in range(n_words):
            ov += popcount64(pat[w] & ep_patterns[s, w])
        if ov > best_ov:
            best_ov = ov
            best_pos = i
    return best_pos, best_ov


@njit(parallel=True, cache=True)
def episodic_similarity_batch(
    query_packed: NDArray[np.uint64],
    ep_patterns: NDArray[np.uint64],
    k_active: int,
) -> NDArray[np.float32]:
    """Compute normalized Kanerva bit-overlap similarity against occupied prototypes."""
    batch_size = query_packed.shape[0]
    n_mem = ep_patterns.shape[0]
    n_words = ep_patterns.shape[1]
    sims = np.zeros((batch_size, n_mem), dtype=np.float32)
    inv_k = np.float32(1.0 / float(k_active))
    for b in prange(batch_size):
        for m in range(n_mem):
            ov = 0
            for w in range(n_words):
                ov += popcount64(query_packed[b, w] & ep_patterns[m, w])
            sims[b, m] = np.float32(ov) * inv_k
    return sims


@njit(cache=True)
def unpack_packed_sdr_batch(
    packed: NDArray[np.uint64],
    k_active: int,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Unpack bit-packed episodic SDRs back into sparse indices and unit-norm weights."""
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


class EpisodicMemoryStore:
    """Bit-packed Kanerva/Hopfield episodic store strictly capped at <= 65,536 bytes.

    Maintains fixed-size preallocated NumPy buffers so memory cannot grow under overflow,
    uses surprise-gated prototype consolidation and class-balanced eviction, and provides
    stratified class-balanced replay batches alongside stateless similarity readouts.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.capacity = config.episodic_capacity
        self.n_words = config.sdr_dim // 64
        self.max_bytes = min(config.episodic_max_bytes, EPISODIC_HARD_LIMIT_BYTES)

        # Resident bit-packed arrays (strictly bounded at initialization)
        self.patterns = np.zeros((self.capacity, self.n_words), dtype=np.uint64)
        self.labels = np.full(self.capacity, -1, dtype=np.int16)
        self.counts = np.zeros(self.capacity, dtype=np.float32)
        self.valid = np.zeros(self.capacity, dtype=np.uint8)

        # Write-side counters (never touched during stateless inference)
        self.writes_accepted = 0
        self.merges_consolidated = 0
        self.evictions = 0

        if self.nbytes() > self.max_bytes or self.nbytes() > EPISODIC_HARD_LIMIT_BYTES:
            raise ValueError(
                f"EpisodicMemoryStore byte payload ({self.nbytes()} B) exceeds hard cap "
                f"({self.max_bytes} B / {EPISODIC_HARD_LIMIT_BYTES} B)"
            )

    def __repr__(self) -> str:
        return (
            f"EpisodicMemoryStore(occupied={self.occupied}/{self.capacity}, "
            f"kib={self.nbytes() / 1024.0:.2f}/{self.max_bytes / 1024.0:.2f})"
        )

    @property
    def occupied(self) -> int:
        """Number of currently occupied prototype slots."""
        return int(self.valid.sum())

    def nbytes(self) -> int:
        """Exact sum of ``.nbytes`` across all resident arrays in this episodic store."""
        return int(
            self.patterns.nbytes
            + self.labels.nbytes
            + self.counts.nbytes
            + self.valid.nbytes
        )

    def array_bytes(self) -> dict[str, int]:
        """Per-array ``.nbytes`` breakdown for resident memory accounting."""
        return {
            "patterns": int(self.patterns.nbytes),
            "labels": int(self.labels.nbytes),
            "counts": int(self.counts.nbytes),
            "valid": int(self.valid.nbytes),
        }

    def per_class_counts(self) -> dict[int, int]:
        """Return exact prototype counts for each class currently stored."""
        valid_labels = self.labels[self.valid == 1]
        if valid_labels.size == 0:
            return {}
        counts_arr = np.bincount(
            valid_labels.astype(np.int64),
            minlength=self.config.n_classes,
        )
        return {c: int(counts_arr[c]) for c in range(counts_arr.size) if counts_arr[c] > 0}

    def summary(self) -> dict[str, Any]:
        """Return read-only memory byte usage, utilization, and per-class prototype counts."""
        bytes_used = self.nbytes()
        occupied = self.occupied
        return {
            "bytes_used": bytes_used,
            "kib_used": float(bytes_used) / 1024.0,
            "max_bytes": self.max_bytes,
            "capacity": self.capacity,
            "occupied": occupied,
            "utilization": float(occupied) / float(self.capacity),
            "per_class_counts": self.per_class_counts(),
            "writes_accepted": self.writes_accepted,
            "merges_consolidated": self.merges_consolidated,
            "evictions": self.evictions,
            "array_bytes": self.array_bytes(),
        }

    def _pack_indices(self, top_indices: NDArray[np.intp]) -> NDArray[np.uint64]:
        pat = np.zeros(self.n_words, dtype=np.uint64)
        for idx in top_indices:
            val = int(idx)
            pat[val >> 6] |= np.uint64(1) << np.uint64(val & 63)
        return pat

    def _evict_slot(self, slot: int) -> None:
        self.valid[slot] = 0
        self.labels[slot] = -1
        self.counts[slot] = np.float32(0.0)
        self.evictions += 1

    def _rebalance_class_quotas(self, quota: int) -> None:
        """Trim over-represented classes back to the fair per-class quota."""
        for c in range(self.config.n_classes):
            c_slots = np.flatnonzero((self.valid == 1) & (self.labels == c))
            while c_slots.size > quota:
                vic_pos = int(np.argmin(self.counts[c_slots]))
                self._evict_slot(int(c_slots[vic_pos]))
                c_slots = np.flatnonzero((self.valid == 1) & (self.labels == c))

    def _evict_from_most_overrepresented(self, exclude_class: int) -> int | None:
        """Free one slot from the class(es) holding the highest prototype count."""
        valid_idx = np.flatnonzero((self.valid == 1) & (self.labels != exclude_class))
        if valid_idx.size == 0:
            return None
        labs = self.labels[valid_idx]
        cls_counts = np.bincount(labs.astype(np.int64), minlength=self.config.n_classes)
        max_cnt = int(cls_counts.max())
        if max_cnt <= 0:
            return None
        tied_classes = np.flatnonzero(cls_counts == max_cnt)
        over_slots = np.flatnonzero((self.valid == 1) & np.isin(self.labels, tied_classes))
        if over_slots.size == 0:
            return None
        vic_slot = int(over_slots[int(np.argmin(self.counts[over_slots]))])
        self._evict_slot(vic_slot)
        return vic_slot

    def write_batch(
        self,
        active_idx: NDArray[np.int32],
        packed_bits: NDArray[np.uint64],
        labels: NDArray[np.int64],
        seen_mask: NDArray[np.uint8],
        class_seen_total: NDArray[np.int64],
        rng: np.random.Generator,
    ) -> None:
        """Insert/consolidate bit-packed prototypes via surprise gating & balanced eviction."""
        if labels.size == 0:
            return
        for cls in np.unique(labels):
            seen_mask[int(cls)] = 1
        n_seen = max(1, int(seen_mask.sum()))
        quota = max(1, self.capacity // n_seen)
        self._rebalance_class_quotas(quota)

        k_active = self.config.k_active
        sdr_dim = self.config.sdr_dim
        limit = self.config.episodic_insert_limit
        merge_threshold = self.config.episodic_merge_threshold

        for cls in np.unique(labels):
            c = int(cls)
            mask = labels == c
            c_idx = active_idx[mask]
            c_packed = packed_bits[mask]
            class_seen_total[c] += int(c_idx.shape[0])

            # Compute class medoid/centroid SDR first as a dense anchor prototype
            freq = np.bincount(c_idx.ravel(), minlength=sdr_dim)
            cent_top = np.argpartition(freq, sdr_dim - k_active)[sdr_dim - k_active :]
            cent_pat = self._pack_indices(cent_top)

            n_exemplars = min(int(c_packed.shape[0]), limit)
            candidates = [cent_pat] + [c_packed[i] for i in range(n_exemplars)]
            c_slots = np.empty(0, dtype=np.intp)
            slots_dirty = True

            for cand_i, pat in enumerate(candidates):
                if slots_dirty:
                    c_slots = np.flatnonzero((self.valid == 1) & (self.labels == c))
                    slots_dirty = False
                surprise = 1.0
                if c_slots.size > 0:
                    best_pos, best_ov = find_best_match_in_slots(pat, self.patterns, c_slots)
                    best_sim = float(best_ov) / float(k_active)
                    surprise = 1.0 - best_sim
                    if cand_i > 0 and best_sim >= merge_threshold:
                        # Low surprise: reinforce matching prototype without consuming capacity
                        self.counts[c_slots[best_pos]] += np.float32(1.0)
                        self.merges_consolidated += 1
                        continue

                if c_slots.size < quota:
                    empty_slots = np.flatnonzero(self.valid == 0)
                    slot: int | None = (
                        int(empty_slots[0])
                        if empty_slots.size > 0
                        else self._evict_from_most_overrepresented(exclude_class=c)
                    )
                    if slot is not None:
                        self.patterns[slot] = pat
                        self.labels[slot] = c
                        self.counts[slot] = np.float32(50.0 if cand_i == 0 else 1.0)
                        self.valid[slot] = 1
                        self.writes_accepted += 1
                        slots_dirty = True
                        continue

                if cand_i > 0 and c_slots.size > 0:
                    # High-surprise reservoir replacement within class c's own quota
                    non_anchor = c_slots[self.counts[c_slots] < 25.0]
                    if non_anchor.size > 0:
                        accept_prob = min(
                            1.0,
                            (float(c_slots.size) / float(max(1, int(class_seen_total[c]))))
                            * (0.75 + 0.5 * surprise),
                        )
                        if rng.random() < accept_prob:
                            vic = int(non_anchor[int(np.argmin(self.counts[non_anchor]))])
                            self.patterns[vic] = pat
                            self.labels[vic] = c
                            self.counts[vic] = np.float32(1.0)
                            self.evictions += 1
                            self.writes_accepted += 1

    def sample_replay(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        only_classes: set[int] | None = None,
        noise_bits: int = 0,
    ) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.int64]] | None:
        """Sample a stratified, class-balanced replay batch from occupied bit-packed prototypes."""
        valid_idx = np.flatnonzero(self.valid == 1)
        if valid_idx.size == 0 or batch_size < 1:
            return None

        present_cls = np.unique(self.labels[valid_idx])
        if only_classes is not None:
            present_cls = np.array(
                [int(c) for c in present_cls if int(c) in only_classes],
                dtype=np.int16,
            )
        if present_cls.size == 0:
            return None

        n_cls = int(present_cls.size)
        base_per_cls = batch_size // n_cls
        remainder = batch_size % n_cls

        # Allocate exact stratified counts so every seen class is replayed evenly
        class_quotas = np.full(n_cls, base_per_cls, dtype=np.int64)
        if remainder > 0:
            extra_cls = rng.choice(n_cls, size=remainder, replace=False)
            class_quotas[extra_cls] += 1

        chosen: list[NDArray[np.intp]] = []
        for idx_c, c in enumerate(present_cls):
            n_pick = int(class_quotas[idx_c])
            if n_pick == 0:
                continue
            c_idx = valid_idx[self.labels[valid_idx] == c]
            if n_pick <= c_idx.size:
                pick = rng.choice(c_idx, size=n_pick, replace=False)
            else:
                # Cycle cleanly through all prototypes before repeating any slot
                reps = n_pick // c_idx.size
                rem = n_pick % c_idx.size
                parts = [rng.permutation(c_idx) for _ in range(reps)]
                if rem > 0:
                    parts.append(rng.choice(c_idx, size=rem, replace=False))
                pick = np.concatenate(parts)
            chosen.append(pick)

        all_pick = np.concatenate(chosen)
        perm = rng.permutation(all_pick.size)
        all_pick = all_pick[perm]

        packed = self.patterns[all_pick]
        labels = self.labels[all_pick].astype(np.int64)
        idx, val = unpack_packed_sdr_batch(packed, self.config.k_active)

        if noise_bits > 0 and self.config.k_active > noise_bits:
            n_rep = idx.shape[0]
            k_act = idx.shape[1]
            drop_cols = rng.integers(0, k_act, size=(n_rep, noise_bits))
            rows = np.arange(n_rep, dtype=np.intp)[:, None]
            val[rows, drop_cols] = np.float32(0.0)
            norms = np.linalg.norm(val, axis=1, keepdims=True)
            val /= np.maximum(norms, np.float32(1e-8))

        return idx, val, labels

    def query_class_probabilities(
        self,
        query_packed: NDArray[np.uint64],
        unseen_mask: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """Statelessly compute class probabilities and peak similarities from stored prototypes."""
        valid_idx = np.flatnonzero(self.valid == 1)
        if valid_idx.size == 0:
            return None

        sims = episodic_similarity_batch(
            query_packed,
            self.patterns[valid_idx],
            self.config.k_active,
        )
        ep_labs = self.labels[valid_idx]
        n_samples = int(query_packed.shape[0])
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

        p_ep = masked_softmax(ep_logits, unseen_mask, inplace=True)
        peak_sim = sims.max(axis=1, keepdims=True)
        return p_ep, np.asarray(peak_sim, dtype=np.float32)
