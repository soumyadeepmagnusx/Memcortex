"""Stateless dual-pathway continual learner with episodic and neocortical readouts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from memcortex._math import evaluate_predictions
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, RESIDENT_HARD_LIMIT_BYTES, Config
from memcortex.encoder import EncodedSDR, KWTASparseEncoder, validate_feature_batch
from memcortex.memory import EpisodicMemoryStore
from memcortex.plasticity import MetaplasticConsolidator

_CKPT_FORMAT_VERSION = "memcortex-ckpt-v1"
_REQUIRED_CKPT_KEYS = frozenset(
    {
        "format_version",
        "config_json",
        "rng_state_json",
        "train_ops_stats_json",
        "encoder_indptr",
        "encoder_indices",
        "encoder_weights",
        "ep_patterns",
        "ep_labels",
        "ep_counts",
        "ep_valid",
        "ep_counters",
        "w_slow",
        "b_slow",
        "w_anchor",
        "b_anchor",
        "omega",
        "omega_b",
        "seen_mask",
        "class_seen_total",
    }
)


def _checked_copy(archive: Any, key: str, dst: NDArray[Any]) -> None:
    """Validate array shape compatibility before copying checkpoint payload into ``dst``."""
    arr = np.asarray(archive[key])
    if arr.shape != dst.shape:
        raise ValueError(
            f"Checkpoint array {key!r} has shape {arr.shape}, expected {dst.shape}"
        )
    np.copyto(dst, arr)


def _encode_utf8_array(text: str) -> NDArray[np.uint8]:
    """Encode a UTF-8 string into a pickle-free uint8 NumPy array."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()


def _decode_utf8_array(arr: NDArray[np.uint8]) -> str:
    """Decode a UTF-8 uint8 NumPy array back into a Python string."""
    try:
        return bytes(np.asarray(arr, dtype=np.uint8)).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corrupt UTF-8 metadata array in checkpoint: {exc}") from exc


def _decode_json_array(arr: NDArray[np.uint8], key: str) -> Any:
    """Decode a UTF-8 JSON NumPy array cleanly, normalizing malformed payloads to ValueError."""
    raw = _decode_utf8_array(arr)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON metadata in checkpoint {key!r}: {exc}") from exc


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
    """Dual-pathway continual learner combining bit-packed memory and metaplastic consolidation."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self.encoder = KWTASparseEncoder(config)
        self.memory = EpisodicMemoryStore(config)
        self.plasticity = MetaplasticConsolidator(config)

        # Training-only cumulative telemetry (never modified during predict/evaluate)
        self.train_ops_stats: dict[str, int] = {
            "samples_trained": 0,
            "tasks_fitted": 0,
            "wake_synaptic_ops": 0,
            "replay_synaptic_ops": 0,
        }

        self._assert_memory_budgets()

    def __repr__(self) -> str:
        seen = int((self.plasticity.seen_mask > 0).sum())
        rb = self.resident_bytes()
        return (
            f"DualPathwayModel(sdr_dim={self.config.sdr_dim}, k_active={self.config.k_active}, "
            f"seen_classes={seen}/{self.config.n_classes}, "
            f"episodic={self.episodic_occupied}/{self.memory.capacity}, "
            f"total_mb={rb['total_mb']:.4f})"
        )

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
        return self.memory.occupied

    def memory_summary(self) -> dict[str, Any]:
        """Return read-only episodic byte usage, occupancy, and per-class counts."""
        return self.memory.summary()

    def resident_bytes(self) -> dict[str, Any]:
        """Return exact ``.nbytes`` across every resident NumPy array, broken down by component."""
        enc = self.encoder.resident_bytes()
        ep_detail = self.memory.array_bytes()
        ep_total = self.memory.nbytes()
        slow = self.plasticity.resident_bytes()

        enc_total = int(enc["total_bytes"])
        slow_total = int(slow["total_bytes"])
        total_bytes = enc_total + ep_total + slow_total
        return {
            "encoder": enc,
            "episodic": {**ep_detail, "total_bytes": ep_total},
            "slow_neocortical": slow,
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
        self.memory.write_batch(
            encoded.active_indices[perm_ep],
            encoded.packed_bits[perm_ep],
            y_arr[perm_ep],
            self.plasticity.seen_mask,
            self.plasticity.class_seen_total,
            self._rng,
        )

        if epochs is None:
            n_epochs = self.config.epochs
        elif isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
        else:
            n_epochs = epochs

        if replay_steps is None:
            n_replay = self.config.replay_steps
        elif (
            isinstance(replay_steps, bool)
            or not isinstance(replay_steps, int)
            or replay_steps < 0
        ):
            raise ValueError(f"replay_steps must be a non-negative integer, got {replay_steps!r}")
        else:
            n_replay = replay_steps
        batch_size = self.config.batch_size

        task_classes = {int(c) for c in np.unique(y_arr)}
        old_classes = {
            c
            for c in range(self.config.n_classes)
            if self.plasticity.seen_mask[c] > 0 and c not in task_classes
        }
        has_old = len(old_classes) > 0

        wake_batches = 0
        replay_samples = 0
        for ep in range(n_epochs):
            lr_ep = self.config.slow_lr * (self.config.slow_lr_decay**ep)
            perm = self._rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                b = perm[start : start + batch_size]
                comb_idx = encoded.active_indices[b]
                comb_val = encoded.active_values[b]
                comb_y = y_arr[b]
                if has_old:
                    n_old = len(old_classes)
                    rep_bs = max(batch_size, n_old * 16)
                    # Align to exact multiple of old classes for stratified balance
                    rep_bs = ((rep_bs + n_old - 1) // n_old) * n_old
                    replayed = self.memory.sample_replay(
                        rep_bs,
                        self._rng,
                        only_classes=old_classes,
                        noise_bits=self.config.replay_noise_bits,
                    )
                    if replayed is not None:
                        rep_idx, rep_val, rep_y = replayed
                        comb_idx = np.vstack([comb_idx, rep_idx])
                        comb_val = np.vstack([comb_val, rep_val])
                        comb_y = np.concatenate([comb_y, rep_y])
                        replay_samples += int(rep_y.shape[0])

                self.plasticity.step(comb_idx, comb_val, comb_y, lr=lr_ep, meta_scale=1.0)
                wake_batches += 1

        if consolidate and n_replay > 0:
            n_seen = max(1, int(self.plasticity.seen_mask.sum()))
            raw_sleep_bs = max(self.config.replay_batch_size, n_seen * 10)
            sleep_bs = ((raw_sleep_bs + n_seen - 1) // n_seen) * n_seen
            for _ in range(n_replay):
                replayed = self.memory.sample_replay(
                    sleep_bs,
                    self._rng,
                    noise_bits=self.config.replay_noise_bits,
                )
                if replayed is None:
                    break
                rep_idx, rep_val, rep_y = replayed
                replay_samples += int(rep_y.shape[0])
                self.plasticity.step(
                    rep_idx,
                    rep_val,
                    rep_y,
                    lr=self.config.slow_lr * 0.35,
                    meta_scale=0.5,
                )

        if consolidate:
            self.plasticity.consolidate_task(encoded.active_indices, y_arr, task_classes)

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
            "episodic_summary": self.memory.summary(),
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

    def predict_proba(self, x: ArrayLike) -> NDArray[np.float32]:
        """Compute task-agnostic class probabilities without mutating internal state."""
        encoded = self.encoder.encode(x)
        n_samples = encoded.batch_size
        n_classes = self.config.n_classes

        if not np.any(self.plasticity.seen_mask > 0):
            return np.full(
                (n_samples, n_classes),
                np.float32(1.0 / float(n_classes)),
                dtype=np.float32,
            )

        unseen_mask = self.plasticity.seen_mask == 0
        p_slow = self.plasticity.predict_probabilities(encoded, unseen_mask)
        if self.config.episodic_blend_weight == 0.0:
            return p_slow

        ep_out = self.memory.query_class_probabilities(encoded.packed_bits, unseen_mask)
        if ep_out is None:
            return p_slow
        p_ep, peak_sim = ep_out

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
        return evaluate_predictions(
            preds,
            y_arr,
            resident_bytes=self.resident_bytes(),
            ops_per_image=self.active_synaptic_ops_per_image(),
        )

    def save(self, path: str | Path) -> Path:
        """Persist full model weights, episodic store, config, and RNG state as pickle-free .npz."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")

        payload: dict[str, NDArray[Any]] = {
            "format_version": _encode_utf8_array(_CKPT_FORMAT_VERSION),
            "config_json": _encode_utf8_array(self.config.to_json()),
            "rng_state_json": _encode_utf8_array(json.dumps(self._rng.bit_generator.state)),
            "train_ops_stats_json": _encode_utf8_array(json.dumps(self.train_ops_stats)),
            "encoder_indptr": self.encoder.indptr,
            "encoder_indices": self.encoder.indices,
            "encoder_weights": self.encoder.weights,
            "ep_patterns": self.memory.patterns,
            "ep_labels": self.memory.labels,
            "ep_counts": self.memory.counts,
            "ep_valid": self.memory.valid,
            "ep_counters": np.array(
                [
                    self.memory.writes_accepted,
                    self.memory.merges_consolidated,
                    self.memory.evictions,
                ],
                dtype=np.int64,
            ),
            "w_slow": self.plasticity.w_slow,
            "b_slow": self.plasticity.b_slow,
            "w_anchor": self.plasticity.w_anchor,
            "b_anchor": self.plasticity.b_anchor,
            "omega": self.plasticity.omega,
            "omega_b": self.plasticity.omega_b,
            "seen_mask": self.plasticity.seen_mask,
            "class_seen_total": self.plasticity.class_seen_total,
        }

        try:
            with tmp_path.open("wb") as fh:
                savez_fn = cast(Any, np.savez)
                savez_fn(fh, allow_pickle=False, **payload)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> DualPathwayModel:
        """Restore a checkpoint saved by :meth:`save` with ``allow_pickle=False``."""
        in_path = Path(path)
        with np.load(in_path, allow_pickle=False) as archive:
            if "format_version" not in archive:
                raise ValueError(f"Invalid checkpoint archive (missing format_version): {in_path}")
            version = _decode_utf8_array(archive["format_version"])
            if version != _CKPT_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint version {version!r}, expected {_CKPT_FORMAT_VERSION!r}"
                )
            missing = sorted(_REQUIRED_CKPT_KEYS - set(archive.files))
            if missing:
                raise ValueError(f"Checkpoint archive missing required keys: {missing}")

            config = Config.from_json(_decode_utf8_array(archive["config_json"]))
            model = cls(config)

            indptr = np.array(archive["encoder_indptr"], dtype=np.int32, copy=True)
            idx_dtype = np.int16 if config.input_dim <= 32_767 else np.int32
            indices = np.array(archive["encoder_indices"], dtype=idx_dtype, copy=True)
            weights = np.array(archive["encoder_weights"], dtype=np.float32, copy=True)
            if (
                indptr.ndim != 1
                or indptr.shape[0] != config.sdr_dim + 1
                or int(indptr[0]) != 0
                or bool(np.any(np.diff(indptr) < 0))
            ):
                raise ValueError(
                    f"Corrupt encoder_indptr in checkpoint (shape={indptr.shape})"
                )
            if (
                indices.ndim != 1
                or weights.ndim != 1
                or indices.size != weights.size
                or int(indptr[-1]) != int(indices.size)
            ):
                raise ValueError(
                    "Corrupt encoder CSR dimensions in checkpoint "
                    f"(nnz={int(indptr[-1])}, indices={indices.size}, weights={weights.size})"
                )
            if indices.size > 0 and (
                int(indices.min()) < 0
                or int(indices.max()) >= config.input_dim
                or not bool(np.all(np.isfinite(weights)))
            ):
                raise ValueError("Corrupt encoder CSR indices or non-finite weights in checkpoint")
            model.encoder.indptr = indptr
            model.encoder.indices = indices
            model.encoder.weights = weights

            _checked_copy(archive, "ep_patterns", model.memory.patterns)
            _checked_copy(archive, "ep_labels", model.memory.labels)
            _checked_copy(archive, "ep_counts", model.memory.counts)
            _checked_copy(archive, "ep_valid", model.memory.valid)
            if bool(np.any(model.memory.valid > 1)):
                raise ValueError("Corrupt ep_valid flags in checkpoint")
            valid_labs = model.memory.labels[model.memory.valid == 1]
            if valid_labs.size > 0 and (
                int(valid_labs.min()) < 0 or int(valid_labs.max()) >= config.n_classes
            ):
                raise ValueError("Corrupt out-of-range ep_labels in checkpoint")

            ep_counters = np.asarray(archive["ep_counters"], dtype=np.int64)
            if ep_counters.shape != (3,):
                raise ValueError(
                    f"Checkpoint array 'ep_counters' has shape {ep_counters.shape}, expected (3,)"
                )
            model.memory.writes_accepted = int(ep_counters[0])
            model.memory.merges_consolidated = int(ep_counters[1])
            model.memory.evictions = int(ep_counters[2])

            _checked_copy(archive, "w_slow", model.plasticity.w_slow)
            _checked_copy(archive, "b_slow", model.plasticity.b_slow)
            _checked_copy(archive, "w_anchor", model.plasticity.w_anchor)
            _checked_copy(archive, "b_anchor", model.plasticity.b_anchor)
            _checked_copy(archive, "omega", model.plasticity.omega)
            _checked_copy(archive, "omega_b", model.plasticity.omega_b)
            _checked_copy(archive, "seen_mask", model.plasticity.seen_mask)
            _checked_copy(archive, "class_seen_total", model.plasticity.class_seen_total)

            rng_state = _decode_json_array(archive["rng_state_json"], "rng_state_json")
            if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
                raise ValueError(
                    f"Unsupported bit generator in checkpoint: {rng_state!r}"
                )
            try:
                bit_gen = np.random.PCG64()
                bit_gen.state = cast(Any, rng_state)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Malformed PCG64 RNG state in checkpoint: {exc}") from exc
            model._rng = np.random.Generator(bit_gen)

            raw_stats = _decode_json_array(
                archive["train_ops_stats_json"], "train_ops_stats_json"
            )
            if not isinstance(raw_stats, dict):
                raise ValueError("Corrupt train_ops_stats_json in checkpoint")
            model.train_ops_stats = {str(k): int(v) for k, v in raw_stats.items()}

        model._assert_memory_budgets()
        return model
