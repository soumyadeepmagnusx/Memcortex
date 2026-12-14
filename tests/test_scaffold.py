"""Scaffold verification tests for package metadata and strict NumbaWarning gating."""

from __future__ import annotations

import sys
import warnings

import numba
import pytest

import memcortex


def test_package_version_and_no_dl_frameworks() -> None:
    """Verify package exports version and does not pull in PyTorch or TensorFlow."""
    assert memcortex.__version__ == "0.1.0"
    assert "torch" not in sys.modules
    assert "tensorflow" not in sys.modules


def test_numba_warning_treated_as_error() -> None:
    """Verify pytest fails if any NumbaWarning is emitted."""
    with pytest.raises(numba.NumbaWarning, match="strict gate check"):
        warnings.warn("strict gate check", numba.NumbaWarning, stacklevel=1)
