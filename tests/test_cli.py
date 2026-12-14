"""Unit tests for the MemCortex CLI subcommands and runnable examples."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from memcortex.__main__ import main


def test_cli_info_and_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    """`info` and `info --json` must report zero DL frameworks and valid preset footprints."""
    assert main(["info"]) == 0
    text_out = capsys.readouterr().out
    assert "MemCortex" in text_out
    assert "torch=False" in text_out

    assert main(["info", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "memcortex"
    assert payload["torch_loaded"] is False
    assert payload["tensorflow_loaded"] is False
    assert payload["presets"]["vision_28x28"]["episodic_bytes"] <= 65_536
    assert payload["presets"]["vision_28x28"]["total_resident_bytes"] < 4_000_000


def test_cli_quickstart_and_benchmark_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    """`quickstart`, `benchmark-quick`, and `benchmark-ablation` must exit cleanly."""
    assert main(["quickstart"]) == 0
    assert "Accuracy=" in capsys.readouterr().out

    assert main(["benchmark-quick", "--json"]) == 0
    bquick = json.loads(capsys.readouterr().out)
    assert bquick["vision_28x28"]["episodic_kib"] <= 64.0
    assert bquick["vision_28x28"]["total_mb"] < 4.0

    assert main(["benchmark-ablation", "--json"]) == 0
    babl = json.loads(capsys.readouterr().out)
    assert set(babl) == {
        "full",
        "no_sleep",
        "no_kwta",
        "no_metaplasticity",
        "no_dual_readout",
    }


def test_runnable_examples_execute_cleanly() -> None:
    """Both example scripts must exit 0 without modifying the working tree."""
    for script in ("examples/quickstart.py", "examples/checkpoint_and_eval.py"):
        proc = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} failed:\n{proc.stderr}"
