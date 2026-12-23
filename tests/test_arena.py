"""The 5 x 5 setup that flew: maps, the 0.45 m rule, and the policy files."""
import json
from pathlib import Path

import numpy as np
import torch

from marlas.arena import MIN_GAP_M, NetworkChooser, RandomMoves, closest_pass, run_episode
from marlas.features import n_features
from marlas.field import hot_map
from marlas.policy import Policy

ROOT = Path(__file__).resolve().parent.parent


def flown_policy():
    net = Policy()
    net.load_state_dict(torch.load(ROOT / 'policies/grid_flown/policy.pt'))
    return net


def test_maps_are_the_ones_we_flew():
    for name, seed in (('A', 20000), ('B', 20001), ('C', 20002)):
        plan = json.loads((ROOT / f'plans/live_map{name}_simple_rule.json').read_text())
        assert np.allclose(plan['field'], hot_map(seed), atol=1e-4)      # the file is rounded


def test_closest_pass_of_two_moves():
    assert closest_pass((0, 0), (0, 1), (0, 1), (0, 0)) == 0          # swapping cells = collision
    assert np.isclose(closest_pass((0, 0), (0, 1), (2, 0), (2, 1)), 1.0)
    assert np.isclose(closest_pass((0, 0), (1, 1), (1, 0), (0, 1)), 0)  # crossing diagonals


def test_drones_never_pass_closer_than_the_rule():
    for seed in range(60):
        paths = run_episode(hot_map(seed), RandomMoves(), moves=8, seed=seed)['paths']
        for k in range(1, len(paths[0])):
            for i in range(3):
                for j in range(i):
                    assert closest_pass(paths[i][k - 1], paths[i][k], paths[j][k - 1], paths[j][k]) >= MIN_GAP_M


def test_policy_in_flight_format_is_the_same_network():
    from live_fly import NumpyPolicy
    net = flown_policy()
    x = np.random.default_rng(0).normal(size=(50, n_features()))
    a = NetworkChooser(net).logits(x)
    b = NumpyPolicy(ROOT / 'policies/grid_flown/policy.npz')(x)
    assert np.allclose(a, b, atol=1e-4)


def test_live_planner_chooses_what_it_chose_in_the_real_flights():
    from live_fly import LivePlanner, NumpyPolicy
    net = NumpyPolicy(ROOT / 'policies/grid_flown/policy.npz')
    for stamp in ('190451', '193136', '194005'):
        flown = json.loads((ROOT / f'flights/2026-11-10_{stamp}_live_plan.json').read_text())
        starts = [p[0] for p in flown['paths']]
        planner = LivePlanner(flown['field'], net, starts, 5, 0.5)
        here = [planner.xy(c) for c in starts]
        for _ in range(5):
            here = planner.next(here)
        assert planner.paths == flown['paths']
