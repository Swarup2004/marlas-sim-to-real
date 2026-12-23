"""What each robot knows about its team (MARLAS section 4.1).

Robot i keeps, for every teammate j, a belief map over the grid of where j is. Between
meetings j is modelled as a random walker over the 8 neighbouring cells (its policy is
unknown). Within the sensing radius (= communication radius) robot i sees j; the two swap
their last l positions, so i's belief collapses to j's cell and i learns what j sampled.
A teammate in range can be missed (false negative); a miss lowers the belief inside the range.

Each robot's reward-map belief starts from the prior. Cells it or a teammate it met sampled
are used up, and value is worn down where teammates are believed to be:
    F_i <- F_i * clip(1 - sum_j b_ij, 0, 1)
"""
import numpy as np

from marlas import ASSUMPTIONS, PAPER
from marlas.env import MOVES


def random_walk(b):
    """One step of the random-walk model on belief maps (..., h, w): mass moves to each of
    the 8 neighbours with probability 1/8; a move off the map stays put, as in the env."""
    h, w = b.shape[-2:]
    out = np.zeros_like(b)
    eighth = b / len(MOVES)
    for dr, dc in MOVES:
        rs = slice(max(0, -dr), h - max(0, dr))  # source cells whose move stays on the map
        cs = slice(max(0, -dc), w - max(0, dc))
        rd = slice(max(0, dr), h - max(0, -dr))
        cd = slice(max(0, dc), w - max(0, -dc))
        out[..., rd, cd] += eighth[..., rs, cs]
        out += eighth                    # every source keeps its 1/8 ...
        out[..., rs, cs] -= eighth[..., rs, cs]  # ... unless that move left it
    return out


class TeamKnowledge:
    def __init__(self, env, comm_radius=PAPER['comm_radius'], history_len=ASSUMPTIONS['history_len'],
                 p_fn=ASSUMPTIONS['p_false_negative'], rng=None):
        self.env = env
        self.radius = comm_radius
        self.l = history_len
        self.p_fn = p_fn
        self.rng = np.random.default_rng(rng)
        self.comm_enabled = True  # False = communication lost: beliefs only predict (paper section 5.3)
        ys, xs = np.mgrid[0:env.h, 0:env.w]
        self._cells = np.stack([ys, xs], axis=-1)

    def reset(self):
        env, n = self.env, self.env.n
        self.belief = np.zeros((n, n, env.h, env.w))  # belief[i, j] = robot i's map of robot j
        if ASSUMPTIONS['starts_known']:
            for j, (r, c) in enumerate(env.pos):
                self.belief[:, j, r, c] = 1.0
        else:
            self.belief[:] = 1.0 / (env.h * env.w)
        self.belief[np.arange(n), np.arange(n)] = 0.0
        self.reward = np.repeat(env.prior[None], n, axis=0)  # reward[i] = robot i's reward-map belief
        self.history = [[tuple(p)] for p in env.pos]
        for i, (r, c) in enumerate(env.pos):
            self._used(i, [(r, c)])
        self.update_reward()

    def in_range(self, a, b):
        d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        return np.hypot(*d) <= self.radius

    def _range_mask(self, i):
        d = self._cells - self.env.pos[i]
        return np.hypot(d[..., 0], d[..., 1]) <= self.radius

    def _used(self, i, cells):
        cells = np.array(cells).reshape(-1, 2)
        self.reward[i, cells[:, 0], cells[:, 1]] = self.env.visited_value

    def update(self):
        """Call once after every env.step()."""
        env, n = self.env, self.env.n
        for i, p in enumerate(env.pos):
            self.history[i].append(tuple(p))
            self._used(i, [p])
        self.belief = random_walk(self.belief)
        self.met = np.zeros((n, n), dtype=bool)
        if self.comm_enabled:
            for i in range(n):
                mask = self._range_mask(i)
                for j in range(n):
                    if i == j:
                        continue
                    seen = self.in_range(env.pos[i], env.pos[j]) and self.rng.random() >= self.p_fn
                    if seen:
                        self.met[i, j] = True
                        self.belief[i, j] = 0.0
                        self.belief[i, j, env.pos[j, 0], env.pos[j, 1]] = 1.0
                        self._used(i, self.history[j][-self.l:])  # j's recent path, swapped on meeting
                    else:
                        b = self.belief[i, j]
                        b[mask] *= self.p_fn  # not seen: j is probably not in range
                        total = b.sum()
                        if total > 0:
                            b /= total
        self.update_reward()

    def update_reward(self):
        occupancy = np.clip(1.0 - self.belief.sum(axis=1), 0.0, 1.0)  # (n, h, w)
        positive = self.reward > 0
        self.reward[positive] *= occupancy[positive]
