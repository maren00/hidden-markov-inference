"""Discrete hidden Markov model and its unrolled factor graph."""

from dataclasses import dataclass

import numpy as np
from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.models import FactorGraph


def _normalize_rows(counts):
    """Turn counts into probabilities; rows without any count stay at zero."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


@dataclass(frozen=True)
class HMM:
    """Time-homogeneous HMM with S hidden states and K symbols.

    ``prior[i] = p(h_1 = i)``, ``transition[i, j] = p(h_t = j | h_{t-1} = i)`` and
    ``emission[i, k] = p(v_t = k | h_t = i)``.
    """

    states: list
    symbols: list
    prior: np.ndarray
    transition: np.ndarray
    emission: np.ndarray

    def __post_init__(self):
        n, k = len(self.states), len(self.symbols)
        if (self.prior.shape, self.transition.shape, self.emission.shape) != ((n,), (n, n), (n, k)):
            raise ValueError("prior, transition and emission do not match states and symbols")

    @classmethod
    def from_sequences(cls, sequences, states, symbols, pseudocount=0.0):
        """Estimate the parameters by counting in fully observed sequences.

        Each sequence is a list of ``(state, symbol)`` pairs. With ``pseudocount=0``
        this is maximum likelihood, and states that never occur get zero rows.
        """
        state_index = {s: i for i, s in enumerate(states)}
        symbol_index = {s: i for i, s in enumerate(symbols)}
        prior = np.full(len(states), float(pseudocount))
        transition = np.full((len(states), len(states)), float(pseudocount))
        emission = np.full((len(states), len(symbols)), float(pseudocount))
        for sequence in sequences:
            previous = None
            for state, symbol in sequence:
                i = state_index[state]
                if previous is None:
                    prior[i] += 1
                else:
                    transition[previous, i] += 1
                emission[i, symbol_index[symbol]] += 1
                previous = i
        return cls(list(states), list(symbols),
                   *(_normalize_rows(c) for c in (prior, transition, emission)))

    def encode(self, observations):
        """Indices of the observed symbols."""
        index = {s: i for i, s in enumerate(self.symbols)}
        return np.array([index[o] for o in observations], dtype=int)

    def prior_factor(self, h):
        return DiscreteFactor([h], [len(self.states)], self.prior, state_names={h: self.states})

    def transition_factor(self, previous, current):
        n = len(self.states)
        return DiscreteFactor([previous, current], [n, n], self.transition,
                              state_names={previous: self.states, current: self.states})

    def emission_factor(self, h, v):
        return DiscreteFactor([h, v], [len(self.states), len(self.symbols)], self.emission,
                              state_names={h: self.states, v: self.symbols})

    def to_factor_graph(self, length):
        """Unroll the model into a pgmpy factor graph with variables h1..hT and v1..vT."""
        factors = [self.prior_factor("h1")]
        factors += [self.transition_factor(f"h{t - 1}", f"h{t}") for t in range(2, length + 1)]
        factors += [self.emission_factor(f"h{t}", f"v{t}") for t in range(1, length + 1)]
        graph = FactorGraph()
        graph.add_nodes_from([f"{x}{t}" for t in range(1, length + 1) for x in "hv"])
        graph.add_factors(*factors)
        graph.add_edges_from([(v, f) for f in factors for v in f.variables])
        graph.check_model()
        return graph
