"""HMM queries answered with belief propagation. Time steps are counted from 1."""

import numpy as np

from .belief_propagation import BeliefPropagation


def _run(hmm, observations, length=None):
    evidence = {f"v{t}": o for t, o in enumerate(observations, start=1)}
    graph = hmm.to_factor_graph(length or len(observations))
    return BeliefPropagation(graph).run(evidence, root="h1")


def filtering(hmm, observations):
    """p(h_t | v_1..v_t), where t is the number of observations."""
    return _run(hmm, observations).marginal(f"h{len(observations)}")


def prediction(hmm, observations, steps=1):
    """p(h_{t+steps} | v_1..v_t), where t is the number of observations."""
    target = len(observations) + steps
    return _run(hmm, observations, length=target).marginal(f"h{target}")


def smoothing(hmm, observations):
    """p(h_t | v_1..v_T) for every t, as an array of shape (T, number of states)."""
    bp = _run(hmm, observations)
    return np.array([bp.marginal(f"h{t}") for t in range(1, len(observations) + 1)])


def log_evidence(hmm, observations):
    """log p(v_1..v_T)."""
    return _run(hmm, observations).log_evidence
