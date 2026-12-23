"""Batched Crazyflie simulator at the attitude/thrust level (torch, B drones at once, CPU).

What the policy commands, every 20 ms (50 Hz, as over the radio):
  tilt toward +x and toward +y (world frame, rad) and collective thrust (share of full thrust).
The firmware's attitude controller then tilts the drone; we model that as a first-order lag.
The flight script turns world tilt into the drone's roll/pitch using the heading (nose +y).

Randomised every episode (domain randomisation), wide on purpose because we have not measured these:
  hover thrust share, thrust curve, motor lag, attitude lag, drag, wind, battery sag over the flight,
  radio delay, position/velocity/tilt noise, start error.
"""
import math
import torch

G = 9.81
CTRL_DT, SUB = 0.02, 4               # 50 Hz control, 4 physics steps per control step
TILT_MAX = math.radians(15)          # largest tilt the policy may ask for
U_NOM, U_RANGE = 0.70, 0.30          # thrust = U_NOM + U_RANGE * action (share of full thrust), 0.40-1.00
E_CLIP, I_CLIP = 0.5, 0.5            # position error and its integral seen by the policy (m, m s)
K_HIST = 5                           # last commands the policy sees (100 ms), so it can allow for delay
OBS_DIM = 3 + 3 + 3 + 2 + 3 + 3 * K_HIST

RAND = dict(hover=(0.55, 0.85),      # thrust share that hovers (Crazyflie ~0.6-0.75 with a deck, more on a low battery)
            curve=(1.0, 1.5),        # force ~ thrust_share ** curve
            motor_tau=(0.015, 0.06), # s
            att_tau=(0.03, 0.12),    # s, how fast the firmware reaches the asked tilt
            att_gain=(0.85, 1.15),   # reached tilt / asked tilt
            tilt_bias=(-0.03, 0.03), # rad, trim error (mis-mounted deck, IMU offset)
            drag=(0.0, 0.3),         # 1/s, linear drag
            wind=(0.0, 0.15),        # m/s^2 steady push, random direction
            gust=(0.0, 0.3),         # m/s^2 random push, changes each step
            sag=(0.0, 0.05),         # hover thrust rises by this share per 10 s (battery; real: ~20% over a 5 min flight)
            act_delay=(0, 5),        # control steps (20 ms) of radio/firmware delay on commands
            obs_delay=(0, 3),        # control steps of delay on the state the policy sees
            pos_noise=(0.0, 0.01),   # m
            vel_noise=(0.0, 0.05),   # m/s
            tilt_noise=(0.0, 0.02))  # rad


def target_velocity(pos, goal, vmax, gain=2.0):
    v = (goal - pos) * gain
    sp = v.norm(dim=-1, keepdim=True)
    return v * torch.clamp(vmax / sp.clamp(min=1e-9), max=1.0)


class Quad:
    """step(action in [-1,1]^3) -> obs, reward, done (per drone; a crashed drone is reset by the trainer)."""

    def __init__(self, B, seed=0, randomise=True, horizon_s=10.0, arena=1.1, rand_scale=1.0):
        self.B, self.randomise, self.arena, self.scale = B, randomise, arena, rand_scale
        self.g = torch.Generator().manual_seed(seed)
        self.T = int(round(horizon_s / CTRL_DT))

    # ---------- randomisation helpers
    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.g)

    def _draw(self, key, n):
        lo, hi = RAND[key]
        if not self.randomise:
            return torch.full((n,), dict(hover=0.70, curve=1.2, motor_tau=0.03, att_tau=0.06, att_gain=1.0).get(key, 0.0))
        mid = {'hover': 0.70, 'curve': 1.2, 'att_gain': 1.0, 'motor_tau': 0.03, 'att_tau': 0.06}.get(key, None)
        if mid is not None and self.scale < 1:      # curriculum: narrower ranges around the middle
            lo, hi = mid + (lo - mid) * self.scale, mid + (hi - mid) * self.scale
        elif self.scale < 1:
            hi = lo + (hi - lo) * self.scale
        if key in ('act_delay', 'obs_delay'):
            return torch.randint(int(lo), int(round(hi)) + 1, (n,), generator=self.g)
        return self._u(n, lo, hi)

    def reset(self, idx=None, start=None, fixed=None):
        """Reset drones idx (all if None). start: (n, 3) positions. fixed: {setting: value} overrides the random draw
        (used by the stress tests; a delay may then exceed the training range)."""
        self.fixed = fixed if idx is None else getattr(self, 'fixed', None)
        if idx is None:
            idx = torch.arange(self.B)
            z = lambda *s: torch.zeros(self.B, *s)
            self.p, self.v, self.tilt, self.thr = z(3), z(3), z(2), z()
            self.ref, self.vref, self.goal, self.integ = z(3), z(3), z(3), z(3)
            self.vmax = z()
            self.t = torch.zeros(self.B, dtype=torch.long)
            self.par = {k: z() for k in RAND}
            self.wdir = z(3)
            L = max(RAND['act_delay'][1], int((self.fixed or {}).get('act_delay', 0))) + 1
            self.abuf = z(L, 3)
            M = max(RAND['obs_delay'][1], int((self.fixed or {}).get('obs_delay', 0))) + 1
            self.obuf = z(M, OBS_DIM)
            self.prev = z(3)
            self.ahist = z(K_HIST, 3)
        n = len(idx)
        if n == 0:
            return
        for k in RAND:
            self.par[k][idx] = self._draw(k, n).float()
        for k, v in (self.fixed or {}).items():
            self.par[k][idx] = float(v)
        ang = self._u(n, 0, 2 * math.pi)
        self.wdir[idx] = torch.stack([ang.cos(), ang.sin(), torch.zeros(n)], -1)
        p0 = start if start is not None else torch.stack([self._u(n, -0.9, 0.9), self._u(n, -0.9, 0.9), self._u(n, 0.35, 0.8)], -1)
        self.ref[idx] = p0
        self.goal[idx] = p0
        self.vref[idx] = 0
        self.vmax[idx] = self._u(n, 0.1, 0.45) if self.randomise else torch.full((n,), 0.3)
        j = 1.0 if self.randomise else 0.0
        self.p[idx] = p0 + j * torch.randn(n, 3, generator=self.g) * torch.tensor([0.05, 0.05, 0.03])
        self.v[idx] = j * torch.randn(n, 3, generator=self.g) * 0.1
        self.tilt[idx] = j * torch.randn(n, 2, generator=self.g) * 0.03
        self.thr[idx] = self.par['hover'][idx]
        self.integ[idx] = 0
        self.t[idx] = 0
        hov_act = ((self.par['hover'][idx] - U_NOM) / U_RANGE).clamp(-1, 1)
        self.abuf[idx] = 0
        self.abuf[idx, :, 2] = hov_act[:, None]
        self.prev[idx] = self.abuf[idx, 0]
        self.ahist[idx] = 0
        self.ahist[idx, :, 2] = hov_act[:, None]
        o = self._obs_now(idx)
        self.obuf[idx] = o[:, None].expand(-1, self.obuf.shape[1], -1).clone()

    def set_goals(self, goal, idx=None):
        """Where each reference point should head (it moves there at vmax, like level 1)."""
        if idx is None:
            self.goal = goal.clone()
        else:
            self.goal[idx] = goal

    def random_goals(self, mask):
        """Every 0.5 s some drones get a new random goal (training)."""
        idx = torch.nonzero(mask).flatten()
        n = len(idx)
        if n == 0:
            return
        g = torch.stack([self._u(n, -1.0, 1.0), self._u(n, -1.0, 1.0), self._u(n, 0.3, 0.9)], -1)
        keep_z = torch.rand(n, generator=self.g) < 0.7          # mostly level flight, like the search task
        g[keep_z, 2] = self.goal[idx[keep_z], 2]
        hold = torch.rand(n, generator=self.g) < 0.15           # sometimes just hover
        g[hold] = self.ref[idx[hold]]
        self.goal[idx] = g

    def _obs_now(self, idx=slice(None)):
        e = (self.p[idx] - self.ref[idx]).clamp(-E_CLIP, E_CLIP)
        return torch.cat([e, self.v[idx], self.vref[idx], self.tilt[idx], self.integ[idx] / I_CLIP, self.ahist[idx].reshape(len(self.p[idx]), -1)], -1)

    def obs(self):
        o = self._obs_now().clone()
        n = self.B
        o[:, 0:3] += torch.randn(n, 3, generator=self.g) * self.par['pos_noise'][:, None]
        o[:, 3:6] += torch.randn(n, 3, generator=self.g) * self.par['vel_noise'][:, None]
        o[:, 9:11] += torch.randn(n, 2, generator=self.g) * self.par['tilt_noise'][:, None]
        o[:, 3:9] /= 0.5                                         # scale velocities
        o[:, 9:11] /= TILT_MAX
        self.obuf = torch.cat([self.obuf[:, 1:], o[:, None]], 1)
        d = self.par['obs_delay'].long()
        return self.obuf[torch.arange(n), self.obuf.shape[1] - 1 - d]

    def step(self, action):
        a = action.clamp(-1, 1)
        self.abuf = torch.cat([self.abuf[:, 1:], a[:, None]], 1)
        d = self.par['act_delay'].long()
        cmd = self.abuf[torch.arange(self.B), self.abuf.shape[1] - 1 - d]
        tilt_cmd = cmd[:, :2] * TILT_MAX * self.par['att_gain'][:, None] + self.par['tilt_bias'][:, None]
        u = (U_NOM + U_RANGE * cmd[:, 2]).clamp(0.05, 1.0)
        pr = self.par
        dt = CTRL_DT / SUB
        sag = 1 + pr['sag'] * (self.t.float() * CTRL_DT / 10.0)        # needs more thrust as battery drops
        fmax = G / (pr['hover'] * sag) ** pr['curve']                   # per unit mass
        for _ in range(SUB):
            self.thr += (u - self.thr) * (dt / pr['motor_tau'])
            self.tilt += (tilt_cmd - self.tilt) * (dt / pr['att_tau'])[:, None]
            f = fmax * self.thr.clamp(min=0) ** pr['curve']
            tx, ty = self.tilt[:, 0], self.tilt[:, 1]
            dirn = torch.stack([tx.tan(), ty.tan(), torch.ones_like(tx)], -1)
            dirn = dirn / dirn.norm(dim=-1, keepdim=True)
            acc = f[:, None] * dirn - self.v * pr['drag'][:, None] + self.wdir * pr['wind'][:, None]
            acc += torch.randn(self.B, 3, generator=self.g) * pr['gust'][:, None]
            acc[:, 2] -= G
            self.v += acc * dt
            self.p += self.v * dt
            # reference point moves toward its goal at vmax, as level 1's drones do
            self.vref = target_velocity(self.ref, self.goal, self.vmax[:, None])
            self.ref += self.vref * dt
        self.t += 1
        e = self.p - self.ref
        self.integ = (self.integ + e * CTRL_DT).clamp(-I_CLIP, I_CLIP)
        dist = e.norm(dim=-1)
        crash = (self.p[:, 2] < 0.05) | (dist > 0.6) | (self.tilt.abs().max(-1).values > 0.7) | (self.p[:, :2].abs().max(-1).values > 1.6)
        r = torch.exp(-dist / 0.1) - 0.1 * (self.v - self.vref).norm(dim=-1) - 0.05 * (a - self.prev).norm(dim=-1) - 0.05 * a[:, :2].norm(dim=-1)
        r = torch.where(crash, torch.full_like(r, -10.0), r)
        self.prev = a.clone()
        self.ahist = torch.cat([a[:, None], self.ahist[:, :-1]], 1)   # newest first
        timeout = self.t >= self.T
        return self.obs(), r, crash, timeout


class PID:
    """Hand-tuned cascade like the firmware's position controller, for comparison. Works on the same obs."""

    def __init__(self, kp=2.0, kv=2.5, ki=1.0, kpz=2.0, kvz=3.0, kiz=2.0):
        self.k = (kp, kv, ki, kpz, kvz, kiz)

    def __call__(self, o):
        kp, kv, ki, kpz, kvz, kiz = self.k
        e, v, vref, integ = o[:, 0:3], o[:, 3:6] * 0.5, o[:, 6:9] * 0.5, o[:, 11:14] * I_CLIP
        vdes = vref - torch.tensor([kp, kp, kpz]) * e
        acc = torch.tensor([kv, kv, kvz]) * (vdes - v) - torch.tensor([ki, ki, kiz]) * integ
        tilt = (acc[:, :2] / G).clamp(-TILT_MAX, TILT_MAX) / TILT_MAX
        thr = (U_NOM * (1 + acc[:, 2] / G) - U_NOM) / U_RANGE
        return torch.cat([tilt, thr[:, None]], -1).clamp(-1, 1)
