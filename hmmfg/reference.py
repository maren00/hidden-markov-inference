"""Plain NumPy forward-backward and Viterbi.

Independent of pgmpy: used to check the factor-graph code and to run the larger
experiments, where building thousands of factor objects would be slow.
"""

import numpy as np


def forward_backward(hmm, observations):
    """Return filtered marginals, smoothed marginals (both T x S) and log p(v)."""
    likelihood = hmm.emission[:, hmm.encode(observations)].T
    length, n_states = likelihood.shape
    alpha, beta = np.zeros((length, n_states)), np.ones((length, n_states))
    scale = np.zeros(length)
    for t in range(length):
        predicted = hmm.prior if t == 0 else alpha[t - 1] @ hmm.transition
        alpha[t] = predicted * likelihood[t]
        scale[t] = alpha[t].sum()
        if scale[t] == 0:
            raise ValueError("the evidence has probability zero under the model")
        alpha[t] /= scale[t]
    for t in range(length - 2, -1, -1):
        beta[t] = hmm.transition @ (likelihood[t + 1] * beta[t + 1]) / scale[t + 1]
    return alpha, alpha * beta, float(np.log(scale).sum())


def viterbi(hmm, observations):
    """Return ``(states, log_joint)`` for the most likely hidden sequence."""
    with np.errstate(divide="ignore"):
        prior, transition = np.log(hmm.prior), np.log(hmm.transition)
        likelihood = np.log(hmm.emission[:, hmm.encode(observations)].T)
    score = prior + likelihood[0]
    back = []
    for row in likelihood[1:]:
        candidates = score[:, None] + transition
        back.append(candidates.argmax(axis=0))
        score = candidates.max(axis=0) + row
    best = int(score.argmax())
    log_joint = float(score[best])
    if log_joint == -np.inf:
        return None, log_joint
    path = [best]
    for pointers in reversed(back):
        path.append(int(pointers[path[-1]]))
    return [hmm.states[i] for i in reversed(path)], log_joint
