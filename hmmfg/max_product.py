"""Most likely hidden sequence by max-product messages (Viterbi) on pgmpy factors."""

import numpy as np


def map_sequence(hmm, observations):
    """Return ``(states, log_joint)`` with the sequence h* that maximises p(h, v).

    Messages run from the last step to the first; the states are then read off from the
    first step to the last. ``log_joint`` is log p(h*, v), or -inf if v is impossible.
    """
    length = len(observations)
    emissions = [hmm.emission_factor(f"h{t}", "v").reduce([("v", o)], inplace=False)
                 for t, o in enumerate(observations, start=1)]

    messages = [None] * length  # messages[t] is a factor over the hidden variable of step t
    log_scale = 0.0
    for t in range(length - 1, 0, -1):
        product = hmm.transition_factor(f"h{t}", f"h{t + 1}") * emissions[t]
        if messages[t] is not None:
            product = product * messages[t]
        message = product.maximize([f"h{t + 1}"], inplace=False)
        peak = message.values.max()
        if peak == 0:
            return None, -np.inf
        message.values = message.values / peak
        log_scale += float(np.log(peak))
        messages[t - 1] = message

    states = []
    for t in range(length):
        if t == 0:
            score = hmm.prior_factor("h1") * emissions[0]
        else:
            step = hmm.transition_factor(f"h{t}", f"h{t + 1}")
            score = step.reduce([(f"h{t}", states[-1])], inplace=False) * emissions[t]
        if messages[t] is not None:
            score = score * messages[t]
        best = int(np.argmax(score.values))
        if t == 0:
            if score.values[best] == 0:
                return None, -np.inf
            log_joint = log_scale + float(np.log(score.values[best]))
        states.append(hmm.states[best])
    return states, log_joint
