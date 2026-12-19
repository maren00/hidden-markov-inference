"""Simulated robot that wanders over a coloured 4 x 4 grid with a noisy colour sensor."""

import numpy as np

SIZE = 4
COLORS = ["r", "g", "b", "y"]
# Position "x:y" -> colour, with y growing upwards. The four missing squares are walls.
COLOR_OF = {
    "1:2": "r", "1:3": "g",
    "2:1": "g", "2:3": "b", "2:4": "r",
    "3:1": "y", "3:2": "g", "3:3": "r", "3:4": "y",
    "4:1": "b", "4:2": "y", "4:4": "b",
}
POSITIONS = [f"{x}:{y}" for x in range(1, SIZE + 1) for y in range(1, SIZE + 1)]
MOVES = [(0, 1), (0, -1), (-1, 0), (1, 0)]


def simulate_walk(rng, length=200, sensor_accuracy=0.9):
    """One walk as a list of ``(position, perceived colour)`` pairs.

    The robot starts in a random free square and tries one of four directions at every
    step. If a wall or the border is in the way, it stays. The sensor returns the true
    colour with probability ``sensor_accuracy`` and otherwise one of the other three.
    """
    position = str(rng.choice(list(COLOR_OF)))
    walk = []
    for _ in range(length):
        color = COLOR_OF[position]
        if rng.random() >= sensor_accuracy:
            color = str(rng.choice([c for c in COLORS if c != color]))
        walk.append((position, color))
        dx, dy = MOVES[rng.integers(4)]
        x, y = map(int, position.split(":"))
        target = f"{x + dx}:{y + dy}"
        position = target if target in COLOR_OF else position
    return walk


def simulate_walks(n_walks, length=200, sensor_accuracy=0.9, seed=0):
    rng = np.random.default_rng(seed)
    return [simulate_walk(rng, length, sensor_accuracy) for _ in range(n_walks)]


def to_grid(belief):
    """Arrange a distribution over POSITIONS as an image with y growing upwards."""
    return np.asarray(belief).reshape(SIZE, SIZE).T[::-1]
