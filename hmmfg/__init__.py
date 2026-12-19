"""Inference in hidden Markov models as belief propagation on factor graphs."""

from .belief_propagation import BeliefPropagation
from .max_product import map_sequence
from .model import HMM
from .queries import filtering, log_evidence, prediction, smoothing

__all__ = [
    "HMM",
    "BeliefPropagation",
    "filtering",
    "prediction",
    "smoothing",
    "log_evidence",
    "map_sequence",
]
