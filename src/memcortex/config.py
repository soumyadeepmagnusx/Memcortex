"""Validated configuration dataclasses, presets, and JSON serialization."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

EPISODIC_HARD_LIMIT_BYTES = 65_536
RESIDENT_HARD_LIMIT_BYTES = 4_000_000


def _is_finite_float(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    inclusive_max: bool = True,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None:
        if inclusive_max and value > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
        if not inclusive_max and value >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {value!r}")
    return value


def _require_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    inclusive_min: bool = True,
    max_value: float | None = None,
    inclusive_max: bool = True,
) -> float:
    if not _is_finite_float(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    val = float(value)
    if min_value is not None:
        if (inclusive_min and val < min_value) or (not inclusive_min and val <= min_value):
            op = ">=" if inclusive_min else ">"
            raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None:
        if (inclusive_max and val > max_value) or (not inclusive_max and val >= max_value):
            op = "<=" if inclusive_max else "<"
            raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return val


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
        _require_int("input_dim", self.input_dim, min_value=1)
        _require_int("n_classes", self.n_classes, min_value=2)
        _require_int("sdr_dim", self.sdr_dim, min_value=64)
        if self.sdr_dim % 64 != 0:
            raise ValueError(f"sdr_dim must be a positive multiple of 64, got {self.sdr_dim!r}")
        _require_int(
            "k_active",
            self.k_active,
            min_value=1,
            max_value=self.sdr_dim,
            inclusive_max=False,
        )
        if self.spatial_shape is not None:
            if not isinstance(self.spatial_shape, tuple) or len(self.spatial_shape) != 2:
                raise ValueError(
                    f"spatial_shape must be a 2-tuple (H, W) or None, got {self.spatial_shape!r}"
                )
            h, w = self.spatial_shape
            _require_int("spatial_shape[0]", h, min_value=1)
            _require_int("spatial_shape[1]", w, min_value=1)
            if h * w != self.input_dim:
                raise ValueError(
                    f"spatial_shape {self.spatial_shape!r} must have positive dims with "
                    f"H * W == input_dim ({self.input_dim})"
                )
        if not isinstance(self.patch_sizes, tuple) or len(self.patch_sizes) == 0:
            raise ValueError(
                f"patch_sizes must be non-empty positive ints, got {self.patch_sizes!r}"
            )
        for p in self.patch_sizes:
            _require_int("patch_sizes entry", p, min_value=1)
        _require_float("global_fraction", self.global_fraction, min_value=0.0, max_value=1.0)
        _require_float("gabor_fraction", self.gabor_fraction, min_value=0.0, max_value=1.0)
        _require_int("fan_in", self.fan_in, min_value=1)
        _require_float("eps_norm", self.eps_norm, min_value=0.0, inclusive_min=False)
        if not isinstance(self.graded_sdr, bool):
            raise ValueError(f"graded_sdr must be bool, got {self.graded_sdr!r}")

    def _validate_episodic(self) -> None:
        _require_int(
            "episodic_max_bytes",
            self.episodic_max_bytes,
            min_value=1,
            max_value=EPISODIC_HARD_LIMIT_BYTES,
        )
        _require_int("episodic_capacity", self.episodic_capacity, min_value=1)
        est_bytes = self.estimated_episodic_bytes()
        if est_bytes > self.episodic_max_bytes:
            raise ValueError(
                f"Episodic store footprint ({est_bytes} bytes) exceeds episodic_max_bytes "
                f"({self.episodic_max_bytes} bytes)"
            )
        _require_float(
            "episodic_temperature", self.episodic_temperature, min_value=0.0, inclusive_min=False
        )
        _require_float(
            "episodic_merge_threshold",
            self.episodic_merge_threshold,
            min_value=0.0,
            inclusive_min=False,
            max_value=1.0,
        )
        _require_int("episodic_top_k", self.episodic_top_k, min_value=1)
        _require_float(
            "episodic_blend_weight", self.episodic_blend_weight, min_value=0.0, max_value=1.0
        )
        _require_float(
            "episodic_sim_floor",
            self.episodic_sim_floor,
            min_value=0.0,
            max_value=1.0,
            inclusive_max=False,
        )
        _require_float(
            "episodic_sim_scale", self.episodic_sim_scale, min_value=0.0, inclusive_min=False
        )
        _require_int("episodic_insert_limit", self.episodic_insert_limit, min_value=1)

    def _validate_slow_pathway(self) -> None:
        _require_float("slow_lr", self.slow_lr, min_value=0.0, inclusive_min=False)
        _require_float(
            "slow_lr_decay", self.slow_lr_decay, min_value=0.0, inclusive_min=False, max_value=1.0
        )
        _require_float("slow_l2", self.slow_l2, min_value=0.0)
        _require_float("metaplasticity_strength", self.metaplasticity_strength, min_value=0.0)
        _require_float("neuromod_gain", self.neuromod_gain, min_value=0.0, max_value=2.0)
        _require_float("importance_decay", self.importance_decay, min_value=0.0, max_value=1.0)
        _require_int("epochs", self.epochs, min_value=1)
        _require_int("batch_size", self.batch_size, min_value=1)
        _require_int("replay_steps", self.replay_steps, min_value=0)
        _require_int("replay_batch_size", self.replay_batch_size, min_value=1)
        _require_int(
            "replay_noise_bits",
            self.replay_noise_bits,
            min_value=0,
            max_value=self.k_active,
            inclusive_max=False,
        )
        _require_int(
            "max_resident_bytes",
            self.max_resident_bytes,
            min_value=1,
            max_value=RESIDENT_HARD_LIMIT_BYTES,
        )
        _require_int("seed", self.seed, min_value=0)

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
        valid_fields = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown Config field(s): {unknown}")
        kwargs = dict(data)
        if kwargs.get("spatial_shape") is not None:
            shape = kwargs["spatial_shape"]
            if not isinstance(shape, (list, tuple)) or len(shape) != 2:
                raise ValueError(f"spatial_shape must have length 2, got {shape!r}")
            kwargs["spatial_shape"] = (
                _require_int("spatial_shape[0]", shape[0], min_value=1),
                _require_int("spatial_shape[1]", shape[1], min_value=1),
            )
        if "patch_sizes" in kwargs:
            raw_patches = kwargs["patch_sizes"]
            if not isinstance(raw_patches, (list, tuple)):
                raise ValueError(f"patch_sizes must be a sequence, got {raw_patches!r}")
            kwargs["patch_sizes"] = tuple(
                _require_int("patch_sizes entry", p, min_value=1) for p in raw_patches
            )
        return cls(**kwargs)

    @classmethod
    def from_json(cls, source: str | Path) -> Config:
        """Deserialize ``Config`` from a JSON string or a JSON file path."""
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        else:
            stripped = source.lstrip()
            if stripped.startswith("{") or (
                stripped.startswith("[") and not Path(source).is_file()
            ):
                raw = source
            else:
                raw = Path(source).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Config JSON root must be a JSON object")
        return cls.from_dict(parsed)
