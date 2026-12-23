"""The small version of MARLAS that we fly: a 5 x 5 grid of 0.5 m cells and 3 drones.

Same policy network, features and beliefs as the 30 x 30 paper setup. What changes here:
  - every episode gets a new random value map, so the policy has to read the map
  - the drones always start at (-1, 0), (0, 0) and (+1, 0) metres
  - a move that would bring two drones closer than 0.45 m is not allowed (it is masked out)

The mask is a hard rule. It is used in training and in flight (hardware/live_fly.py).
"""

import itertools

import numpy as np

from marlas import PAPER
from marlas.beliefs import TeamKnowledge
from marlas.env import MOVES, SamplingEnv
from marlas.features import n_features, robot_features
from marlas.field import hot_map
from marlas.metrics import discounted_return

GRID = 5
CELL_M = 0.5
MIN_GAP_M = 0.45
N_DRONES = 3
STARTS = [[0, 2], [2, 2], [4, 2]]                  # cells, = (-1, 0), (0, 0), (+1, 0) metres
COMM_RADIUS = PAPER['comm_radius'] * GRID / 30     # the paper uses 10 cells on a 30 x 30 map

VAL_MAPS = range(10_000, 10_060)                   # pick the best checkpoint
NEW_MAPS = range(500_000, 502_000)                 # final comparison, never seen in training
TEST_MAPS = range(20_000, 20_200)                  # first comparison. Careful: the policy that flew trained on
                                                   # maps 0 to 119,999, so it saw each of these once (docs/07)
FLOWN_MAPS = {'A': 20_000, 'B': 20_001, 'C': 20_002}


def closest_pass(a, b, c, d):
    """Closest distance (m) between two drones flying a->b and c->d (cells) at the same time."""
    px, py = a[0] - c[0], a[1] - c[1]
    qx = (b[0] - a[0]) - (d[0] - c[0])
    qy = (b[1] - a[1]) - (d[1] - c[1])
    qq = qx * qx + qy * qy
    s = 0.0
    if qq > 0:
        s = max(0.0, min(1.0, -(px * qx + py * qy) / qq))
    return ((px + qx * s) ** 2 + (py + qy * s) ** 2) ** 0.5 * CELL_M


def is_safe(i, pos, chosen, new_cell):
    """Can drone i go to new_cell? chosen = moves teammates already picked in this step."""
    for j in range(N_DRONES):
        if j == i:
            continue
        if j in chosen:
            if closest_pass(pos[i], new_cell, pos[j], chosen[j]) < MIN_GAP_M:
                return False
        else:
            dist = ((new_cell[0] - pos[j][0]) ** 2 + (new_cell[1] - pos[j][1]) ** 2) ** 0.5
            if dist * CELL_M < MIN_GAP_M:
                return False
    return True


def allowed_moves(i, pos, chosen):
    """True for each of the 8 moves that stays on the grid and keeps the gap."""
    mask = np.zeros(len(MOVES), dtype=bool)
    for m, (dr, dc) in enumerate(MOVES):
        cell = (pos[i][0] + int(dr), pos[i][1] + int(dc))
        on_grid = 0 <= cell[0] < GRID and 0 <= cell[1] < GRID
        mask[m] = on_grid and is_safe(i, pos, chosen, cell)
    return mask


# ---- the three ways to pick a move ----

class NetworkChooser:
    """The trained policy. sample=True draws a move (training), otherwise it takes the best one."""

    def __init__(self, net, sample=False):
        self.net = net
        self.sample = sample

    def logits(self, features):
        import torch
        with torch.no_grad():
            return self.net(torch.as_tensor(features, dtype=torch.float32)).numpy()

    def pick(self, i, mask, logits, team, pos, rng):
        if self.sample:
            p = np.exp(logits[i] - logits[i].max()) * mask
            p /= p.sum()
            return int(rng.choice(len(MOVES), p=p))
        return int(np.argmax(np.where(mask, logits[i], -1e9)))


class SimpleRule:
    """Always go to the best neighbouring cell. This is the baseline we flew."""

    def pick(self, i, mask, logits, team, pos, rng):
        def value(m):
            return team.reward[i][pos[i][0] + MOVES[m][0], pos[i][1] + MOVES[m][1]]
        return max(np.flatnonzero(mask), key=lambda m: (value(m), -m))


class RandomMoves:
    def pick(self, i, mask, logits, team, pos, rng):
        return int(rng.choice(np.flatnonzero(mask)))


def choose_moves(order, pos, chooser, logits, team, rng):
    """The drones choose one after another, so each one avoids the ones before it."""
    chosen = {}
    action = np.zeros(N_DRONES, dtype=int)
    mask = np.zeros((N_DRONES, len(MOVES)), dtype=bool)
    for i in order:
        mask[i] = allowed_moves(i, pos, chosen)
        if not mask[i].any():
            break
        m = chooser.pick(i, mask[i], logits, team, pos, rng)
        action[i] = m
        chosen[i] = (pos[i][0] + int(MOVES[m][0]), pos[i][1] + int(MOVES[m][1]))
    return chosen, action, mask


def run_episode(field, chooser, moves=5, seed=0, record=False, retry=False):
    """Fly one map in simulation. Returns the value collected, the paths and (record) training data.

    value = collected / best possible (the sum of the top 18 cells for 5 moves).
    If a drone has no safe move left the run ends there and keeps what it collected.
    retry=True first tries the other orders of choosing, as the flight script does.
    """
    env = SamplingEnv(field, n_robots=N_DRONES, horizon=moves, rng=0)
    env.reset(STARTS)
    team = TeamKnowledge(env, comm_radius=COMM_RADIUS, rng=seed)
    team.reset()
    rng = np.random.default_rng(seed)
    feats, actions, masks, rewards = [], [], [], []

    for _ in range(moves):
        f = np.stack([robot_features(team, i) for i in range(N_DRONES)])
        logits = chooser.logits(f) if hasattr(chooser, 'logits') else None
        pos = {i: tuple(int(v) for v in env.pos[i]) for i in range(N_DRONES)}
        orders = list(itertools.permutations(range(N_DRONES))) if retry else [range(N_DRONES)]
        for order in orders:
            chosen, action, mask = choose_moves(order, pos, chooser, logits, team, rng)
            if len(chosen) == N_DRONES:
                break
        if len(chosen) < N_DRONES:
            break

        _, r, _ = env.step(action)
        team.update()
        rewards.append(r)
        if record:
            feats.append(f)
            actions.append(action.copy())
            masks.append(mask)

    paths = [[list(map(int, c)) for c in p] for p in env.paths]
    visited = {tuple(c) for p in paths for c in p}
    best = np.sort(field.ravel())[::-1][:min(GRID * GRID, N_DRONES * (moves + 1))].sum()
    out = {
        'value': float(sum(field[c] for c in visited) / best),
        'score': float(discounted_return(np.array(rewards), PAPER['gamma']).mean()) if rewards else 0.0,
        'cells': len(visited),
        'paths': paths,
        'boxed_in': len(rewards) < moves,
    }
    if record:
        out.update(pad_episode(feats, actions, masks, rewards, moves))
    return out


def pad_episode(feats, actions, masks, rewards, moves):
    """Make every episode the same length so they stack. valid = 0 marks the padding."""
    done = len(rewards)
    pad = moves - done
    return {
        'features': np.array(feats + [np.zeros((N_DRONES, n_features()))] * pad),
        'actions': np.array(actions + [np.zeros(N_DRONES, dtype=int)] * pad),
        'masks': np.array(masks + [np.ones((N_DRONES, len(MOVES)), dtype=bool)] * pad),
        'rewards': np.array(rewards + [np.zeros(N_DRONES)] * pad),
        'valid': np.array([1.0] * done + [0.0] * pad),
    }


def mean_value(chooser, maps, moves=5):
    return float(np.mean([run_episode(hot_map(m), chooser, moves)['value'] for m in maps]))
