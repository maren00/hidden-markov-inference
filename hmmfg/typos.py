"""English text with simulated keyboard typos."""

import re
from pydoc_data.topics import topics

import numpy as np

LETTERS = [chr(ord("a") + i) for i in range(26)]
_ROWS = [("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75)]


def _keyboard_neighbours():
    """Letters on physically adjacent keys of a QWERTY keyboard."""
    place = {c: (i + shift, r) for r, (row, shift) in enumerate(_ROWS) for i, c in enumerate(row)}
    return {a: [b for b in LETTERS
                if b != a and abs(place[a][1] - place[b][1]) <= 1
                and abs(place[a][0] - place[b][0]) <= 1]
            for a in LETTERS}


NEIGHBOURS = _keyboard_neighbours()


def load_words():
    """Lower-case words of the prose in Python's built-in help topics.

    The text ships with every Python installation, so nothing is downloaded or stored
    here. Code blocks, grammar and section titles are dropped: only paragraphs that start
    at the margin, end like a sentence and contain no symbols typical of code are kept.
    The exact text depends on the Python version.
    """
    words, seen = [], set()
    for name in sorted(topics):
        for paragraph in re.split(r"\n\s*\n", topics[name]):
            if paragraph[:1].isspace() or not paragraph.rstrip().endswith((".", ":")):
                continue
            if paragraph in seen or re.search(r"::=|\*\*\*|===|---|>>>", paragraph):
                continue
            seen.add(paragraph)
            prose = re.sub(r'"[^"]*"', " ", paragraph)  # quoted identifiers and code
            words += re.findall(r"[a-z]+", re.sub(r"['’]", "", prose.lower()))
    return words


def add_typos(words, error_rate, seed=0):
    """Replace each letter, with probability ``error_rate``, by a random neighbouring key."""
    rng = np.random.default_rng(seed)
    return ["".join(str(rng.choice(NEIGHBOURS[c])) if rng.random() < error_rate else c
                    for c in word) for word in words]


def split_words(words, test_characters=20_000):
    """Return ``(train, test)``: the first characters (spaces included) are the test text."""
    ends = np.cumsum([len(w) + 1 for w in words])
    cut = int(np.searchsorted(ends, test_characters))
    return words[cut:], words[:cut]
