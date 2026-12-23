"""Multi-robot sampling on a grid, as in MARLAS section 3.

N robots move at the same time, one of 8 moves each per step. A robot collects the value
of the cell it enters, shared equally with any robot entering the same cell, minus a
collision penalty for sharing it. A sampled cell is used up (its value set negative).
"""
import numpy as np

from marlas import ASSUMPTIONS, PAPER

# The 8 moves: (row, col) offsets to the 8-connected neighbours.
MOVES = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])


class SamplingEnv:
    def __init__(self, field, n_robots=PAPER['n_robots'], horizon=PAPER['horizon'],
                 beta_col=PAPER['beta_col'], visited_value=ASSUMPTIONS['visited_value'], rng=None):
        self.prior = np.asarray(field, dtype=float)
        self.h, self.w = self.prior.shape
        self.n = n_robots
        self.horizon = horizon
        self.beta_col = beta_col
        self.visited_value = visited_value
        self.rng = np.random.default_rng(rng)

    def reset(self, starts=None):
        """Start an episode. starts: (n, 2) cells, or None for random distinct cells."""
        if starts is None:
            flat = self.rng.choice(self.h * self.w, size=self.n, replace=False)
            starts = np.stack([flat // self.w, flat % self.w], axis=1)
        self.pos = np.array(starts, dtype=int).reshape(self.n, 2)
        self.field = self.prior.copy()
        if ASSUMPTIONS['start_cell_consumed']:
            self.field[self.pos[:, 0], self.pos[:, 1]] = self.visited_value
        self.t = 0
        self.paths = [[tuple(p)] for p in self.pos]
        return self.pos.copy()

    def step(self, actions):
        """Move every robot; return (positions, rewards per robot, done)."""
        new = self.pos + MOVES[np.asarray(actions, dtype=int)]
        # Boundary: a move off the map leaves the robot in place (ASSUMPTIONS['boundary']).
        off = (new[:, 0] < 0) | (new[:, 0] >= self.h) | (new[:, 1] < 0) | (new[:, 1] >= self.w)
        new[off] = self.pos[off]
        self.pos = new

        cells = self.pos[:, 0] * self.w + self.pos[:, 1]
        _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
        c = counts[inverse]  # robots in each robot's cell
        values = self.field[self.pos[:, 0], self.pos[:, 1]]
        rewards = values / c + self.beta_col * (c > 1)

        self.field[self.pos[:, 0], self.pos[:, 1]] = self.visited_value
        for i, p in enumerate(self.pos):
            self.paths[i].append(tuple(p))
        self.t += 1
        return self.pos.copy(), rewards, self.t >= self.horizon
