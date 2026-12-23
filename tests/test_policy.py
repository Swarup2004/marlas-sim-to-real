"""Checks for the policy and collision handling."""
import numpy as np
import torch

from marlas.env import MOVES
from marlas.features import n_features
from marlas.policy import Policy, overrides
from marlas.train import returns


def test_policy_outputs_8_moves():
    logits = Policy()(torch.zeros(3, n_features()))
    assert logits.shape == (3, 8)


def test_repulsion_moves_away_from_close_teammate():
    pos = np.array([[5, 5], [5, 6]])  # robot 1 is right of robot 0
    forced = overrides(pos, np.zeros(2, dtype=bool), np.random.default_rng(0))
    assert MOVES[forced[0]][1] == -1 and MOVES[forced[1]][1] == 1


def test_far_robots_are_left_to_the_policy():
    pos = np.array([[0, 0], [10, 10]])
    assert (overrides(pos, np.zeros(2, dtype=bool), np.random.default_rng(0)) == -1).all()


def test_returns_are_discounted_sums():
    g = returns(np.array([[[1.0], [1.0], [1.0]]]), 0.5)
    assert np.allclose(g[0, :, 0], [1.75, 1.5, 1.0])
