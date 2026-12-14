"""Validated configuration dataclasses, presets, and JSON serialization."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EPISODIC_HARD_LIMIT_BYTES = 65_536
RESIDENT_HARD_LIMIT_BYTES = 4_000_000


def _is_finite_float(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class Config:
    """Configuration for the MemCortex encoder and dual-pathway learner."""

    input_dim: int = 784
    n_classes: int = 10
    sdr_dim: int = 2048
    k_active: int = 36
    spatial_shape: tuple[int, int] | None = (28, 28)
    patch_sizes: tuple[int, ...] = (5, 7, 9)
    global_fraction: float = 0.15
    gabor_fraction: float = 0.65
    fan_in: int = 49
    eps_norm: float = 0.002
    graded_sdr: bool = True

    episodic_capacity: int = 240
    episodic_max_bytes: int = EPISODIC_HARD_LIMIT_BYTES
    episodic_temperature: float = 0.08
    episodic_merge_threshold: float = 0.65
    episodic_top_k: int = 3
    episodic_blend_weight: float = 0.20
    episodic_sim_floor: float = 0.15
    episodic_sim_scale: float = 0.35
    episodic_insert_limit: int = 2000

    slow_lr: float = 0.50
    slow_lr_decay: float = 0.75
    slow_l2: float = 1e-4
    metaplasticity_strength: float = 0.20
    neuromod_gain: float = 0.25
    importance_decay: float = 0.85
    epochs: int = 3
    batch_size: int = 64
    replay_steps: int = 700
    replay_batch_size: int = 64
    replay_noise_bits: int = 0
    max_resident_bytes: int = RESIDENT_HARD_LIMIT_BYTES
    seed: int = 42

    def __post_init__(self) -> None:
        self._validate_geometry()
        self._validate_episodic()
        self._validate_slow_pathway()

    def _validate_geometry(self) -> None:
        if isinstance(self.input_dim, bool) or self.input_dim < 1:
            raise ValueError(f"input_dim must be a positive integer, got {self.input_dim!r}")
        if isinstance(self.n_classes, bool) or self.n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {self.n_classes!r}")
        if isinstance(self.sdr_dim, bool) or self.sdr_dim < 64 or self.sdr_dim % 64 != 0:
            raise ValueError(
                f"sdr_dim must be a positive multiple of 64, got {self.sdr_dim!r}"
            )
        if isinstance(self.k_active, bool) or not (1 <= self.k_active < self.sdr_dim):
            raise ValueError(
                f"k_active must satisfy 1 <= k_active < sdr_dim ({self.sdr_dim}), "
                f"got {self.k_active!r}"
            )
        if self.spatial_shape is not None:
            if len(self.spatial_shape) != 2:
                raise ValueError(
                    f"spatial_shape must be a 2-tuple (H, W) or None, got {self.spatial_shape!r}"
                )
            h, w = self.spatial_shape
            if h < 1 or w < 1 or h * w != self.input_dim:
                raise ValueError(
                    f"spatial_shape {self.spatial_shape!r} must have positive dims with "
                    f"H * W == input_dim ({self.input_dim})"
                )
        if len(self.patch_sizes) == 0 or any(p < 1 for p in self.patch_sizes):
            raise ValueError(
                f"patch_sizes must be non-empty positive ints, got {self.patch_sizes!r}"
            )
        if not (_is_finite_float(self.global_fraction) and 0.0 <= self.global_fraction <= 1.0):
            raise ValueError(f"global_fraction must be in [0, 1], got {self.global_fraction!r}")
        if not (_is_finite_float(self.gabor_fraction) and 0.0 <= self.gabor_fraction <= 1.0):
            raise ValueError(f"gabor_fraction must be in [0, 1], got {self.gabor_fraction!r}")
        if self.fan_in < 1:
            raise ValueError(f"fan_in must be >= 1, got {self.fan_in!r}")
        if not (_is_finite_float(self.eps_norm) and self.eps_norm > 0.0):
            raise ValueError(f"eps_norm must be finite and > 0, got {self.eps_norm!r}")

    def _validate_episodic(self) -> None:
        if self.episodic_max_bytes <= 0 or self.episodic_max_bytes > EPISODIC_HARD_LIMIT_BYTES:
            raise ValueError(
                f"episodic_max_bytes must be in (0, {EPISODIC_HARD_LIMIT_BYTES}], "
                f"got {self.episodic_max_bytes!r}"
            )
        if self.episodic_capacity < 1:
            raise ValueError(f"episodic_capacity must be >= 1, got {self.episodic_capacity!r}")
        est_bytes = self.estimated_episodic_bytes()
        if est_bytes > self.episodic_max_bytes:
            raise ValueError(
                f"Episodic store footprint ({est_bytes} bytes) exceeds episodic_max_bytes "
                f"({self.episodic_max_bytes} bytes)"
            )
        if not (_is_finite_float(self.episodic_temperature) and self.episodic_temperature > 0.0):
            raise ValueError(
                f"episodic_temperature must be finite and > 0, got {self.episodic_temperature!r}"
            )
        if not (
            _is_finite_float(self.episodic_merge_threshold)
            and 0.0 < self.episodic_merge_threshold <= 1.0
        ):
            raise ValueError(
                "episodic_merge_threshold must be in (0, 1], "
                f"got {self.episodic_merge_threshold!r}"
            )
        if self.episodic_top_k < 1:
            raise ValueError(f"episodic_top_k must be >= 1, got {self.episodic_top_k!r}")
        if not (
            _is_finite_float(self.episodic_blend_weight)
            and 0.0 <= self.episodic_blend_weight <= 1.0
        ):
            raise ValueError(
                f"episodic_blend_weight must be in [0, 1], got {self.episodic_blend_weight!r}"
            )
        if not (_is_finite_float(self.episodic_sim_floor) and 0.0 <= self.episodic_sim_floor < 1.0):
            raise ValueError(
                f"episodic_sim_floor must be in [0, 1), got {self.episodic_sim_floor!r}"
            )
        if not (_is_finite_float(self.episodic_sim_scale) and self.episodic_sim_scale > 0.0):
            raise ValueError(
                f"episodic_sim_scale must be finite and > 0, got {self.episodic_sim_scale!r}"
            )
        if self.episodic_insert_limit < 1:
            raise ValueError(
                f"episodic_insert_limit must be >= 1, got {self.episodic_insert_limit!r}"
            )

    def _validate_slow_pathway(self) -> None:
        if not (_is_finite_float(self.slow_lr) and self.slow_lr > 0.0):
            raise ValueError(f"slow_lr must be finite and > 0, got {self.slow_lr!r}")
        if not (_is_finite_float(self.slow_lr_decay) and 0.0 < self.slow_lr_decay <= 1.0):
            raise ValueError(f"slow_lr_decay must be in (0, 1], got {self.slow_lr_decay!r}")
        if not (_is_finite_float(self.slow_l2) and self.slow_l2 >= 0.0):
            raise ValueError(f"slow_l2 must be finite and >= 0, got {self.slow_l2!r}")
        if not (
            _is_finite_float(self.metaplasticity_strength) and self.metaplasticity_strength >= 0.0
        ):
            raise ValueError(
                "metaplasticity_strength must be finite and >= 0, "
                f"got {self.metaplasticity_strength!r}"
            )
        if not (_is_finite_float(self.neuromod_gain) and 0.0 <= self.neuromod_gain <= 2.0):
            raise ValueError(
                f"neuromod_gain must be in [0, 2], got {self.neuromod_gain!r}"
            )
        if not (_is_finite_float(self.importance_decay) and 0.0 <= self.importance_decay <= 1.0):
            raise ValueError(f"importance_decay must be in [0, 1], got {self.importance_decay!r}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if self.replay_steps < 0:
            raise ValueError(f"replay_steps must be >= 0, got {self.replay_steps!r}")
        if self.replay_batch_size < 1:
            raise ValueError(f"replay_batch_size must be >= 1, got {self.replay_batch_size!r}")
        if self.replay_noise_bits < 0 or self.replay_noise_bits >= self.k_active:
            raise ValueError(
                f"replay_noise_bits must be in [0, k_active), got {self.replay_noise_bits!r}"
            )
        if self.max_resident_bytes <= 0 or self.max_resident_bytes > RESIDENT_HARD_LIMIT_BYTES:
            raise ValueError(
                f"max_resident_bytes must be in (0, {RESIDENT_HARD_LIMIT_BYTES}], "
                f"got {self.max_resident_bytes!r}"
            )

    @property
    def active_sparsity(self) -> float:
        """Fraction of active SDR neurons per sample (``k_active / sdr_dim``)."""
        return float(self.k_active) / float(self.sdr_dim)

    def estimated_episodic_bytes(self) -> int:
        """Exact byte size of the bit-packed episodic store NumPy buffers."""
        n_words = self.sdr_dim // 64
        # uint64[n_words] + int16 label + float32 count + uint8 valid flag
        bytes_per_slot = n_words * 8 + 2 + 4 + 1
        return bytes_per_slot * self.episodic_capacity

    @classmethod
    def vision_28x28(
        cls,
        *,
        n_classes: int = 10,
        seed: int = 42,
        **overrides: Any,
    ) -> Config:
        """Preset tuned for 28x28 class-incremental vision (e.g., Split-MNIST)."""
        params: dict[str, Any] = {
            "input_dim": 784,
            "n_classes": n_classes,
            "sdr_dim": 2048,
            "k_active": 36,
            "spatial_shape": (28, 28),
            "patch_sizes": (5, 7, 9),
            "global_fraction": 0.15,
            "gabor_fraction": 0.65,
            "fan_in": 49,
            "graded_sdr": True,
            "episodic_capacity": 240,
            "episodic_max_bytes": EPISODIC_HARD_LIMIT_BYTES,
            "episodic_blend_weight": 0.20,
            "slow_lr": 0.50,
            "metaplasticity_strength": 0.20,
            "neuromod_gain": 0.25,
            "epochs": 3,
            "replay_steps": 700,
            "replay_noise_bits": 0,
            "seed": seed,
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def streaming(
        cls,
        *,
        input_dim: int = 64,
        n_classes: int = 4,
        seed: int = 42,
        **overrides: Any,
    ) -> Config:
        """Preset tuned for low-latency task-free online feature streams."""
        params: dict[str, Any] = {
            "input_dim": input_dim,
            "n_classes": n_classes,
            "sdr_dim": 1024,
            "k_active": 16,
            "spatial_shape": None,
            "patch_sizes": (5,),
            "global_fraction": 1.0,
            "gabor_fraction": 0.0,
            "fan_in": min(24, input_dim),
            "graded_sdr": True,
            "episodic_capacity": 160,
            "episodic_max_bytes": EPISODIC_HARD_LIMIT_BYTES,
            "episodic_blend_weight": 0.25,
            "slow_lr": 0.35,
            "metaplasticity_strength": 0.05,
            "epochs": 1,
            "batch_size": 32,
            "replay_steps": 120,
            "replay_batch_size": 32,
            "seed": seed,
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def lightweight(
        cls,
        *,
        input_dim: int = 784,
        n_classes: int = 10,
        seed: int = 42,
        **overrides: Any,
    ) -> Config:
        """Ultra-compact preset under ~400 KB total RAM and <= 32 KiB episodic store."""
        spatial = (28, 28) if input_dim == 784 else None
        params: dict[str, Any] = {
            "input_dim": input_dim,
            "n_classes": n_classes,
            "sdr_dim": 1024,
            "k_active": 16,
            "spatial_shape": spatial,
            "patch_sizes": (5, 7),
            "global_fraction": 0.20 if spatial is not None else 1.0,
            "gabor_fraction": 0.65 if spatial is not None else 0.0,
            "fan_in": min(32, input_dim),
            "graded_sdr": True,
            "episodic_capacity": 160,
            "episodic_max_bytes": 32_768,
            "episodic_blend_weight": 0.22,
            "slow_lr": 0.45,
            "metaplasticity_strength": 0.15,
            "epochs": 2,
            "batch_size": 64,
            "replay_steps": 300,
            "replay_batch_size": 64,
            "max_resident_bytes": 1_000_000,
            "seed": seed,
        }
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        data = asdict(self)
        if data["spatial_shape"] is not None:
            data["spatial_shape"] = list(data["spatial_shape"])
        data["patch_sizes"] = list(data["patch_sizes"])
        return data

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize configuration to JSON string and optionally write to ``path``."""
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        """Construct and validate a ``Config`` from a mapping."""
        kwargs = dict(data)
        if kwargs.get("spatial_shape") is not None:
            shape = kwargs["spatial_shape"]
            if len(shape) != 2:
                raise ValueError(f"spatial_shape must have length 2, got {shape!r}")
            kwargs["spatial_shape"] = (int(shape[0]), int(shape[1]))
        if "patch_sizes" in kwargs:
            kwargs["patch_sizes"] = tuple(int(p) for p in kwargs["patch_sizes"])
        return cls(**kwargs)

    @classmethod
    def from_json(cls, source: str | Path) -> Config:
        """Deserialize ``Config`` from a JSON string or a JSON file path."""
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        else:
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = source
            else:
                raw = Path(source).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Config JSON root must be a JSON object")
        return cls.from_dict(parsed)
