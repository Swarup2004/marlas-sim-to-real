"""Checks for team beliefs and features."""
import numpy as np

from marlas.baselines import random_policy
from marlas.beliefs import TeamKnowledge, random_walk
from marlas.env import SamplingEnv
from marlas.features import aggregate, n_features, robot_features
from marlas.field import gmm_field

RIGHT = 4  # MOVES[4] = (0, 1)


def make(n=2, size=20, starts=None, radius=3, p_fn=0.0):
    env = SamplingEnv(gmm_field(size, size, rng=0), n_robots=n, horizon=50, rng=0)
    env.reset(starts)
    team = TeamKnowledge(env, comm_radius=radius, p_fn=p_fn, rng=0)
    team.reset()
    return env, team


def test_random_walk_keeps_mass_and_spreads_to_8_neighbours():
    b = np.zeros((5, 5))
    b[2, 2] = 1.0
    out = random_walk(b)
    assert np.isclose(out.sum(), 1.0) and out[2, 2] == 0 and np.isclose(out[1, 1], 1 / 8)


def test_random_walk_corner_mass_stays_on_map():
    b = np.zeros((4, 4))
    b[0, 0] = 1.0
    out = random_walk(b)
    assert np.isclose(out.sum(), 1.0) and np.isclose(out[0, 0], 5 / 8)  # 5 of 8 moves leave the map


def test_starts_are_known_and_own_belief_is_empty():
    env, team = make(starts=[[0, 0], [10, 10]])
    assert team.belief[0, 1, 10, 10] == 1.0 and team.belief[0, 0].sum() == 0


def test_far_teammate_belief_spreads():
    env, team = make(starts=[[0, 0], [15, 15]])
    env.step([RIGHT, RIGHT])
    team.update()
    assert np.isclose(team.belief[0, 1].sum(), 1.0) and team.belief[0, 1].max() < 1.0


def test_meeting_collapses_belief_and_swaps_paths():
    env, team = make(starts=[[5, 5], [5, 9]], radius=3)
    for _ in range(3):  # robot 0 walks right toward robot 1 (which also walks right)
        env.step([RIGHT, RIGHT])
        team.update()
    env.step([RIGHT, 3])
    team.update()  # robot 1 turns back left, now within 3 cells
    assert team.met[0, 1]
    r, c = env.pos[1]
    assert team.belief[0, 1, r, c] == 1.0
    for cell in team.history[1]:
        assert team.reward[0][cell] == env.visited_value  # robot 0 knows what robot 1 sampled


def test_lost_communication_only_predicts():
    env, team = make(starts=[[5, 5], [5, 7]], radius=3)
    team.comm_enabled = False
    env.step([RIGHT, RIGHT])
    team.update()
    assert not team.met.any() and team.belief[0, 1].max() < 1.0


def test_reward_belief_wears_down_where_teammates_may_be():
    env, team = make(starts=[[0, 0], [10, 10]])
    before = team.reward[0].copy()
    env.step([RIGHT, RIGHT])
    team.update()
    near = tuple(env.pos[1])
    assert team.reward[0][near] <= before[near] and (team.reward[0] <= np.maximum(before, 0) + 1e-12).all()


def test_aggregate_levels_and_centre():
    maps = np.zeros((1, 30, 30))
    maps[0, 15, 15] = 9.0
    f = aggregate(maps, (15, 15), levels=(1, 3))
    assert f.shape == (18,) and f[4] == 9.0 and np.isclose(f[9 + 4], 1.0)  # centre block of side 3: 9 / 9


def test_off_map_is_zero_in_on_map_channel():
    env, team = make(starts=[[0, 0], [10, 10]])
    f = robot_features(team, 0)
    assert f.shape == (n_features(),)
    on_map_level0 = f[3 * 3 * 9: 3 * 3 * 9 + 9]  # channel 3, level 0
    assert on_map_level0[0] == 0 and on_map_level0[4] == 1


def test_features_through_a_whole_episode():
    env, team = make(n=5, size=30, radius=10, p_fn=0.05)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        _, _, done = env.step(random_policy(env, rng))
        team.update()
        feats = np.stack([robot_features(team, i) for i in range(env.n)])
        assert np.isfinite(feats).all()
    assert np.allclose(team.belief.sum(axis=(2, 3))[~np.eye(5, dtype=bool)], 1.0)
