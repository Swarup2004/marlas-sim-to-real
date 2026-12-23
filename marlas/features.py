"""Multiresolution features around a robot (MARLAS section 4.2).

Each level is a 3 x 3 grid of square blocks centred on the robot; block sides grow with the
level (ASSUMPTIONS['feature_levels'], 1, 3, 9 cells by default), so nearby cells are seen one
by one and far ones as averages. Each block holds the mean of a map over its cells; cells off
the grid count as 0, and an "on map" channel tells the policy where the edges are.

Channels, per robot i (the paper's state: own history, teammate beliefs, reward belief):
    reward     robot i's reward-map belief
    teammates  sum of robot i's beliefs about where teammates are
    history    robot i's own last l positions
    on map     1 on the grid, 0 outside
"""
import numpy as np

from marlas import ASSUMPTIONS

CHANNELS = ('reward', 'teammates', 'history', 'on map')


def n_features(levels=ASSUMPTIONS['feature_levels']):
    return len(CHANNELS) * len(levels) * 9 + 2  # + robot row, col scaled to 0..1


def aggregate(maps, pos, levels=ASSUMPTIONS['feature_levels']):
    """maps: (c, h, w) -> (c * len(levels) * 9,) block means around pos = (row, col)."""
    c, h, w = maps.shape
    pad = 3 * max(levels) // 2
    padded = np.zeros((c, h + 2 * pad, w + 2 * pad))
    padded[:, pad:pad + h, pad:pad + w] = maps
    r, col = pos[0] + pad, pos[1] + pad
    out = []
    for s in levels:
        half = 3 * s // 2
        window = padded[:, r - half:r - half + 3 * s, col - half:col - half + 3 * s]
        out.append(window.reshape(c, 3, s, 3, s).mean(axis=(2, 4)).reshape(c, 9))
    return np.concatenate(out, axis=1).ravel()


def robot_features(team, i):
    """Feature vector of robot i from its TeamKnowledge."""
    env = team.env
    history = np.zeros((env.h, env.w))
    for r, c in team.history[i][-team.l:]:
        history[r, c] = 1.0
    maps = np.stack([team.reward[i], team.belief[i].sum(axis=0), history, np.ones((env.h, env.w))])
    pos = env.pos[i]
    return np.concatenate([aggregate(maps, pos), [pos[0] / max(env.h - 1, 1), pos[1] / max(env.w - 1, 1)]])
