"""The MARLAS policy and how robots act (sections 4.2-4.3).

One policy is shared by every robot: a fully connected network, two tanh layers of 128,
softmax over the 8 moves. Actions are sampled in training and the most likely move is
taken when deployed. Two overrides from the paper sit on top of it:
- within d0 of a teammate, a repulsion away from it, snapped to the nearest of the 8 moves
- a robot that shared a cell last step takes a random move
"""
import numpy as np
import torch
from torch import nn

from marlas import PAPER
from marlas.env import MOVES
from marlas.features import n_features, robot_features


class Policy(nn.Module):
    def __init__(self, n_in=None, hidden=PAPER['hidden']):
        super().__init__()
        n_in = n_in or n_features()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        layers.append(nn.Linear(last, len(MOVES)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # logits; softmax gives the move probabilities

    @torch.no_grad()
    def act(self, feats, rng, sample=True):
        logits = self(torch.as_tensor(feats, dtype=torch.float32))
        if not sample:
            return logits.argmax(dim=-1).numpy()
        p = torch.softmax(logits, dim=-1).numpy().astype(float)
        p /= p.sum(axis=1, keepdims=True)
        return np.array([rng.choice(len(MOVES), p=pi) for pi in p])


def overrides(pos, shared_last_step, rng, d0=PAPER['avoid_radius']):
    """Moves forced by collision handling, or -1 where the policy decides. pos: (n, 2)."""
    n = len(pos)
    forced = np.full(n, -1)
    for i in range(n):
        if shared_last_step[i]:
            forced[i] = rng.integers(len(MOVES))
            continue
        push = np.zeros(2)
        for j in range(n):
            d = pos[i] - pos[j]
            dist = np.hypot(*d)
            if j != i and 0 < dist <= d0:
                push += d / dist ** 2
        if push.any():
            forced[i] = int(np.argmax(MOVES @ push))
    return forced


def rollout(env, team, choose, rng, avoid=True):
    """One episode. choose(feats (n, f)) -> moves (n,). Returns feats (T, n, f), moves (T, n),
    policy_mask (T, n) (False where an override moved the robot), rewards (T, n)."""
    env.reset()
    team.reset()
    feats, moves, mask, rewards = [], [], [], []
    shared = np.zeros(env.n, dtype=bool)
    done = False
    while not done:
        f = np.stack([robot_features(team, i) for i in range(env.n)])
        a = choose(f)
        forced = overrides(env.pos, shared, rng) if avoid else np.full(env.n, -1)
        a = np.where(forced >= 0, forced, a)
        pos, r, done = env.step(a)
        team.update()
        cells = pos[:, 0] * env.w + pos[:, 1]
        shared = np.array([np.sum(cells == c) > 1 for c in cells])
        feats.append(f)
        moves.append(a)
        mask.append(forced < 0)
        rewards.append(r)
    return np.array(feats), np.array(moves), np.array(mask), np.array(rewards)
