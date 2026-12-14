"""Typed Numba decorator helpers so strict mypy type checks kernel signatures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

from numba import njit as _numba_njit

F = TypeVar("F", bound=Callable[..., Any])


def njit(*args: Any, **kwargs: Any) -> Callable[[F], F]:
    """Typed wrapper around ``numba.njit`` preserving decorated function types."""
    return cast(Callable[[F], F], _numba_njit(*args, **kwargs))
