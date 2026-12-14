"""Baseline continual learning implementations with shared ContinualLearner API."""

from __future__ import annotations

from baselines.base import ContinualLearner, MLPContinualLearner
from baselines.budgeted_replay import BudgetedReplay
from baselines.derpp import DERPP300
from baselines.ewc import OnlineEWC
from baselines.lwf import LwF
from baselines.naive_sgd import NaiveSGD
from baselines.replay import Replay300, ReservoirReplayLearner
from baselines.si import OnlineSI

__all__ = [
    "DERPP300",
    "BudgetedReplay",
    "ContinualLearner",
    "LwF",
    "MLPContinualLearner",
    "NaiveSGD",
    "OnlineEWC",
    "OnlineSI",
    "Replay300",
    "ReservoirReplayLearner",
]
