"""Evaluation helpers shared by the experiment script and the notebook."""

import numpy as np

from .model import HMM
from .reference import forward_backward, viterbi
from .robot import COLORS, POSITIONS
from .typos import LETTERS, add_typos


def train_robot_model(walks):
    return HMM.from_sequences(walks, POSITIONS, COLORS)


def decode_robot(hmm, walks):
    """Index of the estimated position per method, arrays of shape (walks, steps)."""
    estimates = {"color only": [], "filtering": [], "smoothing": [], "viterbi": []}
    # Long-run occupancy of the chain: what is known about the position without history.
    occupancy = np.linalg.matrix_power(hmm.transition, 1000)[int(hmm.prior.argmax())]
    for walk in walks:
        colors = [c for _, c in walk]
        filtered, smoothed, _ = forward_backward(hmm, colors)
        estimates["color only"].append(
            (occupancy[:, None] * hmm.emission)[:, hmm.encode(colors)].argmax(axis=0))
        estimates["filtering"].append(filtered.argmax(axis=1))
        estimates["smoothing"].append(smoothed.argmax(axis=1))
        estimates["viterbi"].append([hmm.states.index(s) for s in viterbi(hmm, colors)[0]])
    return {name: np.array(paths) for name, paths in estimates.items()}


def impossible_moves(hmm, paths):
    """Share of consecutive estimates that the transition model forbids."""
    return float((hmm.transition[paths[:, :-1], paths[:, 1:]] == 0).mean())


def train_typo_model(words, error_rate, seed):
    typed = add_typos(words, error_rate, seed)
    return HMM.from_sequences([list(zip(w, t)) for w, t in zip(words, typed)], LETTERS, LETTERS)


def correct_words(hmm, typed):
    """Viterbi correction word by word. Words impossible under the model stay as typed."""
    cache = {}
    for word in typed:
        if word not in cache:
            states, _ = viterbi(hmm, word)
            cache[word] = word if states is None else "".join(states)
    return [cache[word] for word in typed]


def correct_letters(hmm, words, typed):
    """Baseline without context: most likely letter given the typed one and its frequency."""
    frequency = np.bincount(hmm.encode("".join(words)), minlength=len(LETTERS))
    best = (frequency[:, None] * hmm.emission).argmax(axis=0)
    table = {c: hmm.states[best[k]] for k, c in enumerate(LETTERS)}
    return ["".join(table[c] for c in word) for word in typed]


def letter_errors(words, other):
    """Boolean array: does each letter differ from the true text?"""
    return np.array([a != b for w, o in zip(words, other) for a, b in zip(w, o)])
