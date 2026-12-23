"""Simulator for level 1: 3 drones moving freely (no grid moves) over a 5 x 5 value map.

It runs many worlds at once with numpy, because PPO needs a lot of episodes.

Axes are the same as in the room: x to the right, y forward, metres, (0, 0) in the middle.
Cell (r, c) covers x from -1.25 + 0.5 r and y from -1.25 + 0.5 c. A drone collects the value of
a cell the first time any drone is inside it. The start cells count for the score but give no reward.

Score = value collected / value of the whole map.
"""
import numpy as np

from level1.shield import shield
from marlas.field import hot_map  # noqa: F401  (the other files import it from here)

CELL = 0.5       # m
NC = 5           # cells per side
HALF = 1.25      # m, half the side of the map
N = 3            # drones
STARTS = np.array([(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)])

P = dict(
    dt=0.05,            # s, simulation step
    decide_s=0.5,       # s, the policy decides this often
    horizon_s=15.0,     # s, length of a flight
    vmax=0.3,           # m/s
    fence=1.2,          # m, the drones cannot leave this box
    min_gap=0.35,       # m, two drones closer than this lose reward
    gap_penalty=0.05,   # reward lost per simulation step, per drone, for every drone that is too close
)
# How expensive is the gap penalty? One pair inside 0.35 m costs both drones 0.05 every 0.05 s, so the
# team loses 2.0 per second. The whole map is worth less than 1.0, so half a second too close already
# costs more than everything there is to collect. The episode does not end, it just gets very bad.

# Every episode draws new values from these ranges (domain randomisation), so the policy
# cannot rely on one exact drone.
RAND = dict(
    tau=(0.15, 0.45),         # s, how slowly the drone follows a velocity command
    wind=(0.0, 0.04),         # m/s, steady drift in a random direction
    vel_noise=(0.0, 0.03),    # m/s, random velocity error
    obs_noise=(0.0, 0.02),    # m, error of the measured position
    delay_steps=(0, 3),       # simulation steps of delay on the measured position
    vgain=(0.85, 1.1),        # real speed / commanded speed
    start_jitter=(0.0, 0.05),  # m, how far the drones are from their start marks
)


def target_velocity(pos, goal, vmax, gain=2.0):
    """Velocity towards goal: 2 x distance, at most vmax. The flight script uses this same function."""
    v = (goal - pos) * gain
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1, vmax / np.maximum(speed, 1e-9))


def limit_speed(v, vmax):
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1, vmax / np.maximum(speed, 1e-9))


def cell_of(xy):
    return np.clip(np.floor((xy + HALF) / CELL).astype(int), 0, NC - 1)


class World:
    """B worlds at once. Arrays are (B, drones, 2) unless noted.

    target=True:  the action is a point in the room and the drone flies towards it (runs 6 and 7)
    target=False: the action is a velocity (the first runs)
    shielded=True: the safety filter of the flight script also runs (never used in training)
    """

    def __init__(self, B, rng=None, randomise=True, p=None, target=False, shielded=False):
        self.B = B
        self.rng = np.random.default_rng(rng)
        self.randomise = randomise
        self.target = target
        self.shielded = shielded
        self.p = dict(P, **(p or {}))
        self.sub = int(round(self.p['decide_s'] / self.p['dt']))      # simulation steps per decision
        self.T = int(round(self.p['horizon_s'] / self.p['decide_s']))  # decisions per flight
        # own position, own velocity, time left, the 2 other drones, the 25 cells
        self.obs_dim = 2 + 2 + 1 + 2 * (N - 1) + NC * NC

    def _draw(self, key, shape):
        lo, hi = RAND[key]
        if not self.randomise:
            return np.full(shape, {'tau': 0.3, 'vgain': 1.0}.get(key, 0.0))
        if key == 'delay_steps':
            return self.rng.integers(lo, hi + 1, shape)
        return self.rng.uniform(lo, hi, shape)

    def reset(self, fields, starts=None):
        B, rng = self.B, self.rng
        self.prior = np.asarray(fields, float).reshape(B, NC, NC)
        self.total = self.prior.sum((1, 2))
        starts = STARTS if starts is None else np.asarray(starts, float)
        self.pos = np.broadcast_to(starts, (B, N, 2)).copy()
        self.pos += rng.normal(0, 1, (B, N, 2)) * self._draw('start_jitter', (B, 1, 1))
        self.vel = np.zeros((B, N, 2))

        # this episode's drones
        self.tau = self._draw('tau', (B, N, 1))
        self.vgain = self._draw('vgain', (B, N, 1))
        angle = rng.uniform(0, 2 * np.pi, (B, N))
        strength = self._draw('wind', (B, N, 1))
        self.wind = strength * np.stack([np.cos(angle), np.sin(angle)], -1)
        self.vnoise = self._draw('vel_noise', (B, N, 1))
        self.onoise = self._draw('obs_noise', (B, N, 1))
        self.delay = self._draw('delay_steps', (B,)).astype(int)
        self.hist = [self.pos.copy() for _ in range(RAND['delay_steps'][1] + 1)]   # old positions, for the delay

        self.field = self.prior.copy()
        self._collect()                      # the start cells are taken, without reward
        self.collected = (self.prior - self.field).sum((1, 2))
        self.t = 0
        self.min_sep = np.full(B, np.inf)    # closest two drones got in each world
        self.track = [self.pos.copy()]
        return self.obs()

    def _collect(self):
        """Take the value of the cells the drones are in. Two drones in one cell share it."""
        c = cell_of(self.pos)
        flat = c[..., 0] * NC + c[..., 1]
        same = (flat[:, :, None] == flat[:, None, :]).sum(2)
        field = self.field.reshape(self.B, -1)
        value = np.take_along_axis(field, flat, 1).clip(min=0) / same
        np.put_along_axis(field, flat, 0.0, 1)
        return value

    def measured(self):
        """The positions as the policy gets them: a little late and a little wrong."""
        late = np.stack(self.hist)[len(self.hist) - 1 - self.delay, np.arange(self.B)]
        return late + self.rng.normal(0, 1, late.shape) * self.onoise

    def obs(self):
        """What each drone's policy sees: (B, drones, obs_dim), everything scaled to about -1..1."""
        B = self.B
        seen = self.measured()
        peak = self.prior.reshape(B, -1).max(1, keepdims=True)
        out = []
        for i in range(N):
            others = [j for j in range(N) if j != i]
            to_others = (seen[:, others] - seen[:, i:i + 1]).reshape(B, -1) / (2 * HALF)
            out.append(np.concatenate([
                seen[:, i] / HALF,
                self.vel[:, i] / self.p['vmax'],
                np.full((B, 1), 1 - self.t / self.T),
                to_others,                              # this is how a drone knows where the others are
                self.field.reshape(B, -1) / peak,       # value left in every cell
            ], 1))
        return np.stack(out, 1).astype(np.float32)

    def step(self, action):
        """action (B, drones, 2) in -1..1. Returns obs, reward (B, drones), done."""
        p = self.p
        dt = p['dt']
        if self.target:
            self.goal = np.clip(action, -1, 1) * HALF
        else:
            cmd = limit_speed(np.clip(action, -1, 1) * p['vmax'], p['vmax'])

        reward = np.zeros((self.B, N))
        for _ in range(self.sub):
            if self.target:
                cmd = target_velocity(self.pos, self.goal, p['vmax'])
            if self.shielded:
                cmd = shield(self.measured(), cmd)

            # move: the velocity follows the command with a lag, plus drift and noise
            self.vel += (cmd * self.vgain - self.vel) * (dt / self.tau)
            v = self.vel + self.wind + self.rng.normal(0, 1, self.vel.shape) * self.vnoise
            self.pos = np.clip(self.pos + v * dt, -p['fence'], p['fence'])
            self.hist = self.hist[1:] + [self.pos.copy()]

            # reward for new cells, as a share of the map
            got = self._collect()
            reward += got / self.total[:, None]
            self.collected += got.sum(1)

            # penalty for every drone closer than min_gap
            dist = np.linalg.norm(self.pos[:, :, None] - self.pos[:, None, :], axis=-1) + np.eye(N) * 9
            self.min_sep = np.minimum(self.min_sep, dist.min((1, 2)))
            reward -= p['gap_penalty'] * (dist < p['min_gap']).sum(2)
            self.track.append(self.pos.copy())
        self.t += 1
        return self.obs(), reward, self.t >= self.T

    def score(self):
        return self.collected / self.total
