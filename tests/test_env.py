"""Checks for the sampling grid."""
import numpy as np

from marlas import PAPER
from marlas.baselines import greedy_policy, random_policy, run_episode
from marlas.env import MOVES, SamplingEnv
from marlas.field import gmm_field
from marlas.metrics import coverage, discounted_return, pairwise_overlap

RIGHT = 4  # MOVES[4] = (0, 1)
LEFT = 3   # MOVES[3] = (0, -1)


def test_field_is_scaled_to_one():
    f = gmm_field(30, 30, rng=1)
    assert f.shape == (30, 30) and np.isclose(f.max(), 1.0) and f.min() >= 0


def test_moves_are_the_8_neighbours():
    assert len(MOVES) == 8 and len({tuple(m) for m in MOVES}) == 8 and not (MOVES == 0).all(axis=1).any()


def test_reward_is_cell_value_and_cell_is_used_up():
    field = np.zeros((3, 3))
    field[1, 2] = 0.8
    env = SamplingEnv(field, n_robots=1, horizon=5, visited_value=-0.1)
    env.reset([[1, 1]])
    _, r, _ = env.step([RIGHT])
    assert np.isclose(r[0], 0.8) and env.field[1, 2] == -0.1
    _, r, _ = env.step([LEFT])   # back to the start cell, consumed at reset
    _, r, _ = env.step([RIGHT])  # and again onto the used-up cell
    assert np.isclose(r[0], -0.1)


def test_shared_cell_splits_value_and_pays_collision():
    field = np.zeros((1, 3))
    field[0, 1] = 1.0
    env = SamplingEnv(field, n_robots=2, horizon=5, beta_col=-2.0)
    env.reset([[0, 0], [0, 2]])
    _, r, _ = env.step([RIGHT, LEFT])
    assert np.allclose(r, 1.0 / 2 - 2.0)


def test_move_off_the_map_stays_put():
    env = SamplingEnv(np.ones((2, 2)), n_robots=1, horizon=5)
    env.reset([[0, 1]])
    pos, _, _ = env.step([RIGHT])
    assert tuple(pos[0]) == (0, 1)


def test_episode_ends_at_horizon():
    env = SamplingEnv(gmm_field(10, 10, rng=0), n_robots=3, horizon=7, rng=0)
    rewards, paths = run_episode(env, random_policy, np.random.default_rng(0))
    assert rewards.shape == (7, 3) and all(len(p) == 8 for p in paths)


def test_metrics():
    assert np.allclose(discounted_return([[1, 0], [1, 2]], 0.5), [1.5, 1.0])
    assert pairwise_overlap([[(0, 0), (0, 1)], [(0, 1), (0, 2)]]) == 1.0
    prior = np.array([[1.0, 0.5], [0.0, 0.0]])
    assert np.isclose(coverage(prior, [[(0, 0)]], horizon=0), 1.0)


def test_greedy_beats_random():
    field = gmm_field(30, 30, rng=0)
    totals = {}
    for name, policy in [('random', random_policy), ('greedy', greedy_policy)]:
        env = SamplingEnv(field, n_robots=PAPER['n_robots'], horizon=100, rng=0)
        rng = np.random.default_rng(0)
        totals[name] = np.mean([run_episode(env, policy, rng)[0].sum() for _ in range(5)])
    assert totals['greedy'] > totals['random']
