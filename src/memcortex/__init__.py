"""MemCortex: CPU-native neuromorphic continual learning framework."""

from __future__ import annotations

from memcortex.config import (
    EPISODIC_HARD_LIMIT_BYTES,
    RESIDENT_HARD_LIMIT_BYTES,
    Config,
)
from memcortex.encoder import EncodedSDR, KWTASparseEncoder
from memcortex.model import DualPathwayModel

MemCortex = DualPathwayModel
MemCortexConfig = Config

__version__ = "0.1.0"

__all__ = [
    "EPISODIC_HARD_LIMIT_BYTES",
    "RESIDENT_HARD_LIMIT_BYTES",
    "Config",
    "DualPathwayModel",
    "EncodedSDR",
    "KWTASparseEncoder",
    "MemCortex",
    "MemCortexConfig",
    "__version__",
]
