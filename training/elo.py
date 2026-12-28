"""Elo difference with a 95 % interval, from the results of game pairs."""
import math


def elo(pairs):
    """pairs[i]: number of pairs in which side 0 scored i / 2 points out of 2."""
    n = sum(pairs)
    mean = sum(i / 4 * k for i, k in enumerate(pairs)) / n
    var = sum((i / 4 - mean) ** 2 * k for i, k in enumerate(pairs)) / n
    error = 1.96 * math.sqrt(var / n)

    def to_elo(score):
        score = min(max(score, 1e-4), 1 - 1e-4)
        return -400 * math.log10(1 / score - 1)

    return to_elo(mean), (to_elo(mean + error) - to_elo(mean - error)) / 2
