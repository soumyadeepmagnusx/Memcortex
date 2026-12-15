"""Typed Numba decorator helpers so strict mypy type checks kernel signatures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ParamSpec, Protocol, TypeVar, cast

from numba import njit as _numba_njit

P = ParamSpec("P")
R = TypeVar("R")


class NumbaKernel(Protocol[P, R]):
    """Protocol representing a compiled Numba kernel and its ``.py_func`` Python fallback."""

    py_func: Callable[P, R]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...


def njit(*args: Any, **kwargs: Any) -> Callable[[Callable[P, R]], NumbaKernel[P, R]]:
    """Typed wrapper around ``numba.njit`` preserving call signatures and ``.py_func``."""
    return cast(Callable[[Callable[P, R]], NumbaKernel[P, R]], _numba_njit(*args, **kwargs))
