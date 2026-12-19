import numpy as np

from hmmfg.robot import COLOR_OF, POSITIONS, simulate_walks, to_grid
from hmmfg.typos import NEIGHBOURS, add_typos, load_words, split_words


def test_robot_moves_one_free_square_at_most():
    for walk in simulate_walks(20, length=50, seed=1):
        for (a, _), (b, _) in zip(walk, walk[1:]):
            assert b in COLOR_OF
            assert sum(abs(int(p) - int(q)) for p, q in zip(a.split(":"), b.split(":"))) <= 1


def test_sensor_accuracy():
    steps = [s for walk in simulate_walks(50, seed=2) for s in walk]
    assert abs(np.mean([COLOR_OF[p] == c for p, c in steps]) - 0.9) < 0.01


def test_grid_orientation():
    grid = to_grid(np.arange(16))
    assert grid[-1, 0] == POSITIONS.index("1:1")
    assert grid[0, 3] == POSITIONS.index("4:4")
    assert grid[-1, 3] == POSITIONS.index("4:1")


def test_typos_hit_neighbouring_keys_at_the_requested_rate():
    words = ["keyboard"] * 5000
    typed = add_typos(words, 0.2, seed=0)
    pairs = [(a, b) for w, t in zip(words, typed) for a, b in zip(w, t)]
    wrong = [(a, b) for a, b in pairs if a != b]
    assert abs(len(wrong) / len(pairs) - 0.2) < 0.01
    assert all(b in NEIGHBOURS[a] for a, b in wrong)
    assert all(a in NEIGHBOURS[b] for a in NEIGHBOURS for b in NEIGHBOURS[a])


def test_split_is_disjoint_and_complete():
    words = load_words()
    train, test = split_words(words)
    assert test + train == words
    assert 19_000 < sum(len(w) + 1 for w in test) <= 20_000
