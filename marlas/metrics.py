"""The paper's evaluation metrics (section 5)."""
from itertools import combinations

import numpy as np


def discounted_return(rewards, gamma):
    """rewards: (T, n) per step and robot -> discounted return per robot, (n,)."""
    rewards = np.asarray(rewards, dtype=float)
    weights = gamma ** np.arange(len(rewards))
    return weights @ rewards


def pairwise_overlap(paths):
    """Mean number of cells visited by both robots, over all robot pairs."""
    sets = [set(p) for p in paths]
    pairs = list(combinations(sets, 2))
    if not pairs:
        return 0.0
    return float(np.mean([len(a & b) for a, b in pairs]))


def coverage(prior, paths, horizon):
    """Value collected (each cell once) over the most any team could collect in the
    same number of robot-steps: the sum of the highest n * horizon cell values."""
    visited = set().union(*[set(p) for p in paths])
    collected = sum(prior[r, c] for r, c in visited)
    n_best = min(len(paths) * (horizon + 1), prior.size)
    best = np.sort(prior.ravel())[::-1][:n_best].sum()
    return float(collected / best)
