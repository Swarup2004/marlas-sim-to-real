"""Level 1: the reward for getting too close, the safety shield, and the exported weights."""
from pathlib import Path

import numpy as np

from level1.shield import SHIELD_M, shield
from level1.train import load
from level1.world import P, World, hot_map

ROOT = Path(__file__).resolve().parent.parent


def test_too_close_costs_more_than_the_map_is_worth():
    # drones 0 and 1 stand 0.2 m apart for one decision (0.5 s), drone 2 is far away
    world = World(1, 0, randomise=False)
    world.reset([hot_map(0)], starts=np.array([(0.0, 0.0), (0.2, 0.0), (1.0, 1.0)]))
    _, reward, _ = world.step(np.zeros((1, 3, 2)))
    steps = P['decide_s'] / P['dt']
    assert np.isclose(reward[0].sum(), -2 * P['gap_penalty'] * steps)
    assert reward[0].sum() < -0.99            # collecting the whole map gives less than +1


def test_no_penalty_when_far_apart():
    world = World(1, 0, randomise=False)
    world.reset([hot_map(0)])
    _, reward, _ = world.step(np.zeros((1, 3, 2)))
    assert np.allclose(reward, 0)


def test_run6_and_run7_have_the_same_spacing_rule():
    import json
    a, b = (json.loads((ROOT / f'policies/level1_run{r}/config.json').read_text()) for r in (6, 7))
    assert a['world'] == b['world'] and a['randomisation'] == b['randomisation']
    different = {k for k in a['args'] if a['args'][k] != b['args'].get(k)}
    assert different <= {'seed', 'bc', 'out', 'threads'}


def test_shield_only_removes_the_closing_part():
    pos = np.array([[0.0, 0.0], [0.3, 0.0], [1.0, 1.0]])
    vel = np.array([[0.2, 0.1], [-0.2, 0.0], [0.1, 0.1]])
    out = shield(pos, vel)
    assert np.allclose(out, [[0, 0.1], [0, 0], [0.1, 0.1]])
    far = pos * [[1, 1], [(SHIELD_M + 0.1) / 0.3, 1], [1, 1]]
    assert np.allclose(shield(far, vel), vel)


def test_exported_weights_are_the_same_policy():
    from level1_fly import NumpyPolicy
    net, target = load(ROOT / 'policies/level1_run7')
    flying = NumpyPolicy(ROOT / 'policies/level1_run7/policy.npz')
    obs = np.random.default_rng(0).normal(size=(50, 34)).astype(np.float32)
    assert flying.target == target
    assert np.allclose(net.act(obs), flying.act(obs), atol=1e-5)
