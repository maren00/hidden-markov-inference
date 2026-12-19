"""Every query is compared with enumeration of all hidden sequences on small models."""

from itertools import product

import numpy as np
import pytest
from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.inference import BeliefPropagation as PgmpyBeliefPropagation
from pgmpy.models import FactorGraph

from hmmfg import (HMM, BeliefPropagation, filtering, log_evidence, map_sequence, prediction,
                   smoothing)
from hmmfg.reference import forward_backward, viterbi


def random_hmm(seed, n_states=3, n_symbols=2):
    rng = np.random.default_rng(seed)
    return HMM([f"s{i}" for i in range(n_states)], [f"o{i}" for i in range(n_symbols)],
               rng.dirichlet(np.ones(n_states)),
               rng.dirichlet(np.ones(n_states), size=n_states),
               rng.dirichlet(np.ones(n_symbols), size=n_states))


def enumerate_joint(hmm, observations, length=None):
    """p(h_1..h_length, v) as an array with one axis per hidden variable."""
    length = length or len(observations)
    symbols = hmm.encode(observations)
    joint = np.zeros([len(hmm.states)] * length)
    for path in product(range(len(hmm.states)), repeat=length):
        p = hmm.prior[path[0]]
        for a, b in zip(path, path[1:]):
            p *= hmm.transition[a, b]
        for h, v in zip(path, symbols):
            p *= hmm.emission[h, v]
        joint[path] = p
    return joint


def marginal(joint, axis):
    other = tuple(i for i in range(joint.ndim) if i != axis)
    return joint.sum(axis=other) / joint.sum()


CASES = [(seed, ["o0", "o1", "o1", "o0", "o1"][:length]) for seed in range(4)
         for length in (1, 2, 5)]


@pytest.mark.parametrize("seed, observations", CASES)
def test_sum_product_queries_match_enumeration(seed, observations):
    hmm = random_hmm(seed)
    joint = enumerate_joint(hmm, observations)
    last = len(observations) - 1
    expected = [marginal(joint, t) for t in range(len(observations))]
    np.testing.assert_allclose(filtering(hmm, observations), expected[last])
    np.testing.assert_allclose(smoothing(hmm, observations), expected)
    np.testing.assert_allclose(log_evidence(hmm, observations), np.log(joint.sum()))
    future = enumerate_joint(hmm, observations, length=last + 3)
    np.testing.assert_allclose(prediction(hmm, observations, steps=2), marginal(future, last + 2))


@pytest.mark.parametrize("seed, observations", CASES)
def test_max_product_matches_enumeration(seed, observations):
    hmm = random_hmm(seed)
    joint = enumerate_joint(hmm, observations)
    best = np.unravel_index(joint.argmax(), joint.shape)
    for method in (map_sequence, viterbi):
        states, log_joint = method(hmm, observations)
        assert states == [hmm.states[i] for i in best]
        np.testing.assert_allclose(log_joint, np.log(joint.max()))


def test_numpy_reference_matches_enumeration():
    hmm, observations = random_hmm(7), ["o1", "o0", "o0", "o1"]
    filtered, smoothed, log_p = forward_backward(hmm, observations)
    joint = enumerate_joint(hmm, observations)
    np.testing.assert_allclose(smoothed, [marginal(joint, t) for t in range(4)])
    for t in range(4):
        np.testing.assert_allclose(
            filtered[t], marginal(enumerate_joint(hmm, observations[:t + 1]), t))
    np.testing.assert_allclose(log_p, np.log(joint.sum()))


def test_agrees_with_pgmpy_on_the_same_graph():
    hmm, observations = random_hmm(3), ["o0", "o1", "o0"]
    evidence = {f"v{t}": o for t, o in enumerate(observations, start=1)}
    graph = hmm.to_factor_graph(3)
    theirs = PgmpyBeliefPropagation(graph).query(["h2"], evidence=evidence, show_progress=False)
    ours = BeliefPropagation(graph).run(evidence).marginal("h2")
    np.testing.assert_allclose(ours, theirs.values / theirs.values.sum())


def test_result_does_not_depend_on_the_root():
    graph = random_hmm(5).to_factor_graph(4)
    evidence = {"v1": "o0", "v3": "o1"}
    runs = [BeliefPropagation(graph).run(evidence, root=r) for r in ("h1", "h4", "v2")]
    for run in runs[1:]:
        np.testing.assert_allclose(run.log_evidence, runs[0].log_evidence)
        np.testing.assert_allclose(run.marginal("h2"), runs[0].marginal("h2"))


def test_long_chain_does_not_underflow():
    hmm = random_hmm(1)
    observations = [f"o{i}" for i in np.random.default_rng(0).integers(2, size=1500)]
    filtered, smoothed, log_p = forward_backward(hmm, observations)
    bp = BeliefPropagation(hmm.to_factor_graph(1500)).run(
        {f"v{t}": o for t, o in enumerate(observations, start=1)})
    assert log_p < -745  # exp(-745) is already zero in double precision
    np.testing.assert_allclose(bp.log_evidence, log_p)
    np.testing.assert_allclose(bp.marginal("h700"), smoothed[699])
    np.testing.assert_allclose(map_sequence(hmm, observations)[1], viterbi(hmm, observations)[1])


def test_impossible_evidence():
    hmm = HMM(["a", "b"], ["x", "y"], np.array([1.0, 0.0]), np.eye(2), np.eye(2))
    assert log_evidence(hmm, ["x", "y"]) == -np.inf
    assert map_sequence(hmm, ["x", "y"]) == (None, -np.inf)
    assert viterbi(hmm, ["x", "y"]) == (None, -np.inf)
    with pytest.raises(ValueError, match="probability zero"):
        filtering(hmm, ["x", "y"])


def test_graph_with_a_loop_is_rejected():
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    factors = [DiscreteFactor(p, [2, 2], np.ones(4)) if i else
               DiscreteFactor(p, [2, 2], [1, 2, 3, 4]) for i, p in enumerate(pairs)]
    graph = FactorGraph()
    graph.add_nodes_from("abc")
    graph.add_factors(*factors)
    graph.add_edges_from([(v, f) for f in factors for v in f.variables])
    with pytest.raises(ValueError, match="loop"):
        BeliefPropagation(graph).run()


def test_parameters_are_relative_frequencies():
    hmm = HMM.from_sequences([[("a", "x"), ("b", "y"), ("b", "x")], [("a", "x")]],
                             ["a", "b", "c"], ["x", "y"])
    np.testing.assert_allclose(hmm.prior, [1, 0, 0])
    np.testing.assert_allclose(hmm.transition, [[0, 1, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(hmm.emission, [[1, 0], [0.5, 0.5], [0, 0]])
