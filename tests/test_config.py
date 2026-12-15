"""Unit tests for validated Config presets and JSON round-tripping."""

from __future__ import annotations

from pathlib import Path

import pytest

from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, RESIDENT_HARD_LIMIT_BYTES, Config


def test_presets_have_valid_sparsity_and_budgets() -> None:
    """All built-in presets must enforce ~1-2% sparsity and strict memory budgets."""
    presets = [
        Config.vision_28x28(),
        Config.streaming(),
        Config.lightweight(),
    ]
    for cfg in presets:
        assert 0.01 <= cfg.active_sparsity <= 0.025
        assert cfg.estimated_episodic_bytes() <= cfg.episodic_max_bytes
        assert cfg.episodic_max_bytes <= EPISODIC_HARD_LIMIT_BYTES
        assert cfg.max_resident_bytes <= RESIDENT_HARD_LIMIT_BYTES


def test_json_round_trip_string_and_file(tmp_path: Path) -> None:
    """Config serialization must preserve exact fields, tuples, and presets."""
    original = Config.vision_28x28(seed=2026)
    raw_json = original.to_json()
    restored_from_str = Config.from_json(raw_json)
    assert restored_from_str == original
    assert isinstance(restored_from_str.spatial_shape, tuple)
    assert isinstance(restored_from_str.patch_sizes, tuple)

    json_path = tmp_path / "nested" / "config.json"
    original.to_json(json_path)
    restored_from_file = Config.from_json(json_path)
    assert restored_from_file == original

    streaming_cfg = Config.streaming()
    restored_stream = Config.from_json(streaming_cfg.to_json())
    assert restored_stream == streaming_cfg
    assert restored_stream.spatial_shape is None


def test_config_validation_rejects_invalid_values() -> None:
    """Invalid geometry, sparsity, or memory budgets must raise ValueError."""
    with pytest.raises(ValueError, match="multiple of 64"):
        Config(sdr_dim=100)

    with pytest.raises(ValueError, match="k_active"):
        Config(sdr_dim=256, k_active=0)

    with pytest.raises(ValueError, match="k_active"):
        Config(sdr_dim=256, k_active=256)

    with pytest.raises(ValueError, match="spatial_shape"):
        Config(input_dim=784, spatial_shape=(28, 27))

    with pytest.raises(ValueError, match="episodic_max_bytes"):
        Config(episodic_max_bytes=EPISODIC_HARD_LIMIT_BYTES + 1)

    with pytest.raises(ValueError, match="exceeds episodic_max_bytes"):
        Config(sdr_dim=2048, episodic_capacity=300, episodic_max_bytes=EPISODIC_HARD_LIMIT_BYTES)

    with pytest.raises(ValueError, match="max_resident_bytes"):
        Config(max_resident_bytes=RESIDENT_HARD_LIMIT_BYTES + 1)

    with pytest.raises(ValueError, match="global_fraction"):
        Config(global_fraction=1.5)

    with pytest.raises(ValueError, match="slow_lr"):
        Config(slow_lr=0.0)


def test_config_rejects_booleans_and_remaining_invalid_ranges() -> None:
    """Boolean bypasses and out-of-range numeric hyperparameters must raise ValueError."""
    bad_kwargs: list[dict[str, object]] = [
        {"input_dim": True},
        {"n_classes": True},
        {"sdr_dim": True},
        {"k_active": True},
        {"fan_in": True},
        {"fan_in": 0},
        {"episodic_capacity": True},
        {"episodic_capacity": 0},
        {"epochs": True},
        {"epochs": 0},
        {"batch_size": 0},
        {"replay_steps": -1},
        {"replay_batch_size": 0},
        {"replay_noise_bits": -1},
        {"replay_noise_bits": 36},
        {"seed": True},
        {"seed": -1},
        {"spatial_shape": (1, 2, 3)},
        {"spatial_shape": (True, 784)},
        {"patch_sizes": ()},
        {"patch_sizes": (True,)},
        {"gabor_fraction": -0.1},
        {"eps_norm": 0.0},
        {"episodic_temperature": 0.0},
        {"episodic_merge_threshold": 0.0},
        {"episodic_top_k": 0},
        {"episodic_blend_weight": 1.2},
        {"episodic_sim_floor": 1.0},
        {"episodic_sim_scale": 0.0},
        {"episodic_insert_limit": 0},
        {"slow_lr_decay": 0.0},
        {"slow_l2": -1e-4},
        {"metaplasticity_strength": -0.1},
        {"neuromod_gain": 2.5},
        {"importance_decay": 1.1},
        {"graded_sdr": 1},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            Config(**kwargs)  # type: ignore[arg-type]


def test_config_from_dict_and_from_json_reject_malformed_inputs(tmp_path: Path) -> None:
    """Config deserialization must reject unknown keys, bad sequences, and non-object JSON."""
    with pytest.raises(ValueError, match="Unknown Config"):
        Config.from_dict({"unknown_flag": True})

    with pytest.raises(ValueError, match="spatial_shape"):
        Config.from_dict({"spatial_shape": [28]})

    with pytest.raises(ValueError, match="patch_sizes"):
        Config.from_dict({"patch_sizes": 5})

    with pytest.raises(ValueError, match="JSON object"):
        Config.from_json("[1, 2, 3]")

    bad_json_file = tmp_path / "array.json"
    bad_json_file.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        Config.from_json(bad_json_file)
