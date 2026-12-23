"""Methods to compare with the level 1 policy. All of them fly in the same simulator (level1.world).

GridFollower  flies a finished grid plan (MARLAS or the simple rule) like hardware/team_fly.py:
              the next move starts when all three drones have arrived.
Greedy        every half second each drone heads for the cell with the best value / (distance + 0.5),
              skipping cells another drone has already picked.
"""
import numpy as np

from level1.world import CELL, HALF, N, NC


def centre(cell):
    return (np.asarray(cell, float) + 0.5) * CELL - HALF


class GridFollower:
    def __init__(self, paths_per_world, arrive=0.08):
        self.paths = [[np.array([centre(c) for c in p]) for p in w] for w in paths_per_world]
        self.k = np.ones(len(paths_per_world), int)       # which move each world is on
        self.arrive = arrive                              # m, close enough to count as arrived

    def __call__(self, world):
        action = np.zeros((world.B, N, 2))
        for b in range(world.B):
            paths = self.paths[b]
            last = len(paths[0]) - 1
            goal = np.array([p[min(self.k[b], last)] for p in paths])
            to_goal = goal - world.pos[b]
            if np.all(np.linalg.norm(to_goal, axis=1) < self.arrive) and self.k[b] < last:
                self.k[b] += 1
                goal = np.array([p[self.k[b]] for p in paths])
                to_goal = goal - world.pos[b]
            if world.target:
                action[b] = goal / HALF
            else:
                action[b] = to_goal / world.p['decide_s'] / world.p['vmax']
        return action


class Greedy:
    """With velocities it also pushes drones apart inside 0.6 m. With target points
    (world.target) it only returns the best cells and does not keep the drones apart."""

    def __call__(self, world):
        action = np.zeros((world.B, N, 2))
        targets = np.zeros((world.B, N, 2))
        mid = centre(np.arange(NC))
        cells = np.stack(np.meshgrid(mid, mid, indexing='ij'), -1).reshape(-1, 2)
        for b in range(world.B):
            pos = world.pos[b]
            value = world.field[b].reshape(-1)
            taken = []
            for i in range(N):
                dist = np.linalg.norm(cells - pos[i], axis=1)
                score = np.where(value > 0, value / (dist + 0.5), -np.inf)
                score[taken] = -np.inf
                j = int(np.argmax(score))
                taken.append(j)
                targets[b, i] = cells[j]
                d = cells[j] - pos[i]
                r = np.linalg.norm(d)
                action[b, i] = d / max(r, 1e-6) * min(1.0, r / (world.p['decide_s'] * world.p['vmax']))
            for i in range(N):
                for j in range(N):
                    d = pos[i] - pos[j]
                    r = np.linalg.norm(d)
                    if j != i and r < 0.6:
                        action[b, i] += 6.0 * d / max(r, 1e-3) * (0.6 - r) / 0.6
        return targets / HALF if world.target else action


def plan_value(field, paths):
    """Share of the map's value in the cells of a grid plan."""
    cells = {tuple(c) for p in paths for c in p}
    return sum(field[c] for c in cells) / field.sum()


def run(world, controller, fields):
    world.reset(fields)
    done = False
    while not done:
        _, _, done = world.step(controller(world))
    return world.score(), world.min_sep
