"""Online Naive SGD baseline without continual-learning regularization or replay."""

from __future__ import annotations

from baselines.base import MLPContinualLearner


class NaiveSGD(MLPContinualLearner):
    """Standard online mini-batch SGD + momentum MLP baseline."""
