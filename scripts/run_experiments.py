"""Run both experiments on synthetic data and write results/metrics.json."""

import json
import platform
from pathlib import Path

import numpy as np

from hmmfg import filtering, map_sequence, smoothing
from hmmfg import experiments as ex
from hmmfg.reference import forward_backward, viterbi
from hmmfg.robot import POSITIONS, simulate_walks
from hmmfg.typos import add_typos, load_words, split_words

ERROR_RATES = [0.05, 0.10, 0.15, 0.20, 0.30]
SEEDS = range(5)


def robot():
    hmm = ex.train_robot_model(simulate_walks(200, seed=0))
    test = simulate_walks(200, seed=1)
    truth = np.array([[POSITIONS.index(p) for p, _ in walk] for walk in test])
    methods = {}
    for name, paths in ex.decode_robot(hmm, test).items():
        per_walk = (paths == truth).mean(axis=1)
        methods[name] = {"accuracy": per_walk.mean(), "std_over_walks": per_walk.std(),
                         "impossible_moves": ex.impossible_moves(hmm, paths)}
    differences = []
    for walk in test[:3]:
        colors = [c for _, c in walk]
        filtered, smoothed, _ = forward_backward(hmm, colors)
        differences += [np.abs(smoothing(hmm, colors) - smoothed).max(),
                        np.abs(filtering(hmm, colors[:50]) - filtered[49]).max(),
                        abs(map_sequence(hmm, colors)[1] - viterbi(hmm, colors)[1])]
    return {"train_walks": 200, "test_walks": 200, "steps": 200, "methods": methods,
            "max_difference_pgmpy_vs_numpy": max(differences)}


def typos():
    words = load_words()
    train, test = split_words(words)
    result = {"train_characters": sum(len(w) + 1 for w in train),
              "test_characters": sum(len(w) + 1 for w in test),
              "test_letters": sum(map(len, test)),
              "test_words_in_train_vocabulary": len(set(test) & set(train)) / len(set(test)),
              "rates": {}}
    for rate in ERROR_RATES:
        rows = []
        for seed in SEEDS:
            hmm = ex.train_typo_model(train, rate, seed=100 + seed)
            typed = add_typos(test, rate, seed=seed)
            fixed = ex.correct_words(hmm, typed)
            before, after = ex.letter_errors(test, typed), ex.letter_errors(test, fixed)
            alone = ex.letter_errors(test, ex.correct_letters(hmm, train, typed))
            rows.append({"before": before.mean(), "after": after.mean(),
                         "letter_only": alone.mean(),
                         "typos_fixed": (before & ~after).sum() / before.sum(),
                         "correct_letters_broken": (~before & after).sum() / (~before).sum(),
                         "impossible_words": sum(viterbi(hmm, w)[0] is None for w in typed)})
            if rate == 0.10 and seed == 0:
                sample = sorted(set(typed))[:200]
                result["max_difference_pgmpy_vs_numpy"] = max(
                    abs(map_sequence(hmm, w)[1] - viterbi(hmm, w)[1])
                    for w in sample if viterbi(hmm, w)[0])
        result["rates"][f"{rate:.2f}"] = {
            key: {"mean": np.mean([r[key] for r in rows]), "std": np.std([r[key] for r in rows])}
            for key in rows[0]}
    return result


if __name__ == "__main__":
    metrics = {"data": "synthetic, see hmmfg/robot.py and hmmfg/typos.py",
               "python": platform.python_version(), "robot": robot(), "typos": typos()}
    path = Path(__file__).parents[1] / "results" / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    print(path.read_text())
