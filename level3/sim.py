"""Batched rigid-body Crazyflie simulator at the motor level (torch, B drones at once, CPU).

The policy runs at 100 Hz and outputs four motor forces (share of FMAX each). On the drone, those
forces go to the firmware as thrust + torques with the exact inverse of its own mixer
(power_distribution_quadrotor.c, controlModeForceTorque), so each motor gets the force the policy chose.

Motor layout as in the firmware's mixer (x right... body frame: x forward, y left, z up):
  M1 (+a, -a) front right, M2 (-a, -a) back right, M3 (-a, +a) back left, M4 (+a, +a) front left,
  a = 0.707 * 0.046 m; yaw torque = KQ * (-f1 + f2 - f3 + f4).

The observation is in the "heading frame": the world turned so that the wanted heading is x
(on the drone the wanted heading is the nose along +y, 90 deg; the onboard code turns its data the same way).
"""
import math
import torch

G = 9.81
CTRL_DT, SUB = 0.01, 5               # 100 Hz policy, 500 Hz physics
FMAX = 0.091492681 + 0.067673604     # N per motor at full PWM, firmware's thrust model
ARM = 0.707106781 * 0.046
KQ = 0.005964552                     # yaw torque per N of thrust, firmware
E_CLIP, I_CLIP, K_HIST = 0.5, 0.5, 4
# The drone hands back to the PID past these (l3.maxErr, l3.maxTilt, spin check in l3_controller.c), so the sim
# counts them as a crash: the network must learn to fly inside them.
TRIP_ERR, TRIP_TILT_DEG, TRIP_W = 0.30, 35.0, 20.0
# Soft margin (from run7, 3 Dec): reward penalty growing past TILT_SOFT_DEG so the network keeps clear of the trip.
TILT_SOFT_DEG, TILT_PEN = 20.0, 1.0
# Reference acceleration limit (m/s^2, drawn per drone). None = the reference velocity may jump (runs 1-8 and the
# original tests). The real flights follow the high-level commander's smooth go_to path, so from run9 training uses a limit.
REF_AMAX = None
OBS_DIM = 3 + 9 + 3 + 3 + 3 + 3 + 4 * K_HIST
ACT_DIM = 4
NOM = dict(mass=0.034, jxy=1.66e-5, jz=2.93e-5)

RAND = dict(mass=(0.028, 0.040),       # kg (27 g Crazyflie 2.1 + Lighthouse deck)
            inertia=(0.8, 1.25),       # times the nominal inertia
            gain=(0.75, 1.25),         # real force / modelled force, whole drone (battery, PWM curve)
            motor_spread=(0.0, 0.06),  # per-motor gain differences
            kq=(0.8, 1.2),             # times the yaw torque coefficient
            com=(0.0, 0.002),          # m, centre of mass offset (deck, battery placement)
            motor_tau=(0.015, 0.05),   # s, brushed motor + prop lag
            drag=(0.0, 0.3),           # 1/s
            wind=(0.0, 0.15),          # m/s^2
            gust=(0.0, 0.3),           # m/s^2
            act_delay=(0, 1),          # control steps (the last run, 14, used 0 to 2)
            obs_delay=(0, 2),          # control steps of delay on position and velocity (Lighthouse + estimator);
                                       # attitude and gyro are fresh (onboard, 1 kHz)
            pos_noise=(0.0, 0.005),    # m
            vel_noise=(0.0, 0.03),     # m/s
            gyro_noise=(0.0, 0.05),    # rad/s
            gyro_bias=(0.0, 0.02),     # rad/s
            att_noise=(0.0, 0.02))     # rad


def target_velocity(pos, goal, vmax, gain=2.0):
    v = (goal - pos) * gain
    sp = v.norm(dim=-1, keepdim=True)
    return v * torch.clamp(vmax / sp.clamp(min=1e-9), max=1.0)


def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qrot(q):
    """Quaternion (w, x, y, z) -> rotation matrix body -> world, (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def axis_angle_q(axis, ang):
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.cat([torch.cos(ang / 2)[..., None], axis * torch.sin(ang / 2)[..., None]], -1)


MIX = torch.tensor([[1.0, 1.0, 1.0, 1.0],                  # thrust
                    [-ARM, -ARM, ARM, ARM],                # torque x (roll)
                    [-ARM, ARM, ARM, -ARM],                # torque y (pitch)
                    [-KQ, KQ, -KQ, KQ]])                   # torque z (yaw)
MIX_INV = torch.linalg.inv(MIX)
POS = torch.tensor([[ARM, -ARM, 0.0], [-ARM, -ARM, 0.0], [-ARM, ARM, 0.0], [ARM, ARM, 0.0]])   # motor positions, body
assert torch.allclose(MIX[1], POS[:, 1]) and torch.allclose(MIX[2], -POS[:, 0])


class Quad:
    def __init__(self, B, seed=0, randomise=True, horizon_s=10.0, rand_scale=1.0):
        self.B, self.randomise, self.scale = B, randomise, rand_scale
        self.g = torch.Generator().manual_seed(seed)
        self.T = int(round(horizon_s / CTRL_DT))

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.g)

    def _draw(self, key, n):
        lo, hi = RAND[key]
        mid = dict(mass=0.034, inertia=1.0, gain=1.0, kq=1.0, motor_tau=0.03).get(key)
        if not self.randomise:
            return torch.full((n,), mid if mid is not None else 0.0)
        if self.scale < 1:
            if mid is not None:
                lo, hi = mid + (lo - mid) * self.scale, mid + (hi - mid) * self.scale
            else:
                hi = lo + (hi - lo) * self.scale
        if key in ('act_delay', 'obs_delay'):
            return torch.randint(int(lo), int(round(hi)) + 1, (n,), generator=self.g)
        return self._u(n, lo, hi)

    def hover_action(self, idx):
        f = self.par['mass'][idx] * G / 4 / (self.par['gain'][idx] * FMAX)
        return (2 * f - 1).clamp(-1, 1)

    def reset(self, idx=None, start=None, fixed=None):
        if idx is None:
            self.fixed = fixed
            idx = torch.arange(self.B)
            B = self.B
            z = lambda *s: torch.zeros(B, *s)
            self.p, self.v, self.w, self.f = z(3), z(3), z(3), z(4)
            self.q = torch.zeros(B, 4)
            self.q[:, 0] = 1
            self.ref, self.vref, self.goal, self.integ, self.vmax = z(3), z(3), z(3), z(3), z()
            self.t = torch.zeros(B, dtype=torch.long)
            self.par = {k: z() for k in RAND}
            self.mgain, self.com, self.wdir, self.gbias = z(4), z(3), z(3), z(3)
            L = max(RAND['act_delay'][1], int((fixed or {}).get('act_delay', 0))) + 1
            self.abuf = z(L, 4)
            M = max(RAND['obs_delay'][1], int((fixed or {}).get('obs_delay', 0))) + 1
            self.obuf = z(M, OBS_DIM)
            self.prev = z(4)
            self.ahist = z(K_HIST, 4)
            self.amax = torch.full((B,), float('inf'))
        n = len(idx)
        if n == 0:
            return
        for k in RAND:
            self.par[k][idx] = self._draw(k, n).float()
        for k, v in (self.fixed or {}).items():
            self.par[k][idx] = float(v)
        r = lambda *s: torch.randn(n, *s, generator=self.g)
        self.mgain[idx] = 1 + r(4) * self.par['motor_spread'][idx, None]
        self.com[idx] = r(3) * self.par['com'][idx, None] * torch.tensor([1.0, 1.0, 0.0])
        ang = self._u(n, 0, 2 * math.pi)
        self.wdir[idx] = torch.stack([ang.cos(), ang.sin(), torch.zeros(n)], -1)
        self.gbias[idx] = r(3) * self.par['gyro_bias'][idx, None]
        p0 = start if start is not None else torch.stack([self._u(n, -0.9, 0.9), self._u(n, -0.9, 0.9), self._u(n, 0.35, 0.8)], -1)
        if REF_AMAX is not None:
            self.amax[idx] = self._u(n, *REF_AMAX)
        self.ref[idx] = p0
        self.goal[idx] = p0
        self.vref[idx] = 0
        self.integ[idx] = 0
        self.t[idx] = 0
        self.vmax[idx] = self._u(n, 0.1, 0.45) if self.randomise else torch.full((n,), 0.3)
        j = 1.0 if self.randomise else 0.0
        self.p[idx] = p0 + j * r(3) * torch.tensor([0.05, 0.05, 0.03])
        self.v[idx] = j * r(3) * 0.1
        tilt = j * self._u(n, 0, 0.2)
        yaw = j * r() * 0.1
        q = axis_angle_q(torch.cat([r(2), torch.zeros(n, 1)], -1), tilt)
        self.q[idx] = qmul(axis_angle_q(torch.tensor([0.0, 0.0, 1.0]).expand(n, 3), yaw), q)
        self.w[idx] = j * r(3) * 0.5
        h = self.hover_action(idx)
        self.f[idx] = ((h + 1) / 2 * FMAX * self.par['gain'][idx])[:, None] * self.mgain[idx]
        self.abuf[idx] = h[:, None, None]
        self.ahist[idx] = h[:, None, None]
        self.prev[idx] = h[:, None].expand(n, 4)
        self.obuf[idx] = self._obs_now(idx)[:, None].expand(-1, self.obuf.shape[1], -1).clone()

    def set_goals(self, goal, idx=None):
        if idx is None:
            self.goal = goal.clone()
        else:
            self.goal[idx] = goal

    def random_goals(self, mask):
        idx = torch.nonzero(mask).flatten()
        n = len(idx)
        if n == 0:
            return
        g = torch.stack([self._u(n, -1.0, 1.0), self._u(n, -1.0, 1.0), self._u(n, 0.3, 0.9)], -1)
        keep_z = torch.rand(n, generator=self.g) < 0.7
        g[keep_z, 2] = self.goal[idx[keep_z], 2]
        hold = torch.rand(n, generator=self.g) < 0.15
        g[hold] = self.ref[idx[hold]]
        self.goal[idx] = g

    def _obs_now(self, idx=slice(None), R=None, w=None):
        R = qrot(self.q[idx]) if R is None else R
        w = self.w[idx] if w is None else w
        e = (self.p[idx] - self.ref[idx]).clamp(-E_CLIP, E_CLIP)
        n = R.shape[0]
        return torch.cat([e, R.reshape(n, 9), self.v[idx], self.vref[idx], w / 10.0, self.integ[idx] / I_CLIP,
                          self.ahist[idx].reshape(n, -1)], -1)

    def obs(self):
        n = self.B
        r = lambda *s: torch.randn(n, *s, generator=self.g)
        Rn = qrot(qmul(self.q, axis_angle_q(r(3), r() * self.par['att_noise'])))
        w = self.w + self.gbias + r(3) * self.par['gyro_noise'][:, None]
        o = self._obs_now(R=Rn, w=w).clone()
        o[:, 0:3] += r(3) * self.par['pos_noise'][:, None]
        o[:, 12:15] += r(3) * self.par['vel_noise'][:, None]
        self.obuf = torch.cat([self.obuf[:, 1:], o[:, None]], 1)
        d = self.par['obs_delay'].long()
        late = self.obuf[torch.arange(n), self.obuf.shape[1] - 1 - d]
        o = o.clone()
        o[:, 0:3] = late[:, 0:3]
        o[:, 12:15] = late[:, 12:15]
        return o

    def step(self, action):
        a = action.clamp(-1, 1)
        self.abuf = torch.cat([self.abuf[:, 1:], a[:, None]], 1)
        cmd = self.abuf[torch.arange(self.B), self.abuf.shape[1] - 1 - self.par['act_delay'].long()]
        pr = self.par
        dt = CTRL_DT / SUB
        f_t = ((cmd + 1) / 2 * FMAX) * pr['gain'][:, None] * self.mgain
        J = torch.stack([NOM['jxy'] * pr['inertia'], NOM['jxy'] * pr['inertia'], NOM['jz'] * pr['inertia']], -1)
        arm_pos = POS[None] - self.com[:, None]                        # motor positions from the centre of mass
        for _ in range(SUB):
            self.f += (f_t - self.f) * (dt / pr['motor_tau'])[:, None]
            T = self.f.sum(-1)
            tau = torch.stack([(arm_pos[..., 1] * self.f).sum(-1), -(arm_pos[..., 0] * self.f).sum(-1),
                               KQ * pr['kq'] * (-self.f[:, 0] + self.f[:, 1] - self.f[:, 2] + self.f[:, 3])], -1)
            wd = (tau - torch.cross(self.w, J * self.w, dim=-1)) / J
            self.w += wd * dt
            R = qrot(self.q)
            acc = R[:, :, 2] * (T / pr['mass'])[:, None] - self.v * pr['drag'][:, None] + self.wdir * pr['wind'][:, None]
            acc += torch.randn(self.B, 3, generator=self.g) * pr['gust'][:, None]
            acc[:, 2] -= G
            self.v += acc * dt
            self.p += self.v * dt
            self.q = qmul(self.q, torch.cat([torch.ones(self.B, 1), 0.5 * self.w * dt], -1))
            self.q = self.q / self.q.norm(dim=-1, keepdim=True)
            vt = target_velocity(self.ref, self.goal, self.vmax[:, None])
            if REF_AMAX is not None:
                dv = vt - self.vref
                n_ = dv.norm(dim=-1, keepdim=True)
                vt = self.vref + dv * torch.clamp(self.amax[:, None] * dt / n_.clamp(min=1e-9), max=1.0)
            self.vref = vt
            self.ref += self.vref * dt
        self.t += 1
        e = self.p - self.ref
        self.integ = (self.integ + e * CTRL_DT).clamp(-I_CLIP, I_CLIP)
        R = qrot(self.q)
        dist = e.norm(dim=-1)
        up = R[:, 2, 2]
        head = R[:, 0, 0]
        crash = ((self.p[:, 2] < 0.03) | (dist > TRIP_ERR) | (up < math.cos(math.radians(TRIP_TILT_DEG))) | (self.w.norm(dim=-1) > TRIP_W)
                 | (self.p[:, :2].abs().max(-1).values > 1.6))
        r = (torch.exp(-dist / 0.1) - 0.1 * (self.v - self.vref).norm(dim=-1) - 0.02 * self.w.norm(dim=-1)
             - 0.2 * (1 - head) - 0.05 * (a - self.prev).norm(dim=-1)
             - TILT_PEN * (torch.rad2deg(torch.acos(up.clamp(-1, 1))) - TILT_SOFT_DEG).clamp(min=0) / (TRIP_TILT_DEG - TILT_SOFT_DEG))
        r = torch.where(crash, torch.full_like(r, -10.0), r)
        self.prev = a.clone()
        self.ahist = torch.cat([a[:, None], self.ahist[:, :-1]], 1)
        return self.obs(), r, crash, self.t >= self.T


class PID:
    """Geometric position + attitude controller (Lee et al. style) with nominal mass and inertia: the teacher
    for the warm start and the comparison. Reads the same observation as the policy."""

    def __init__(self, kp=(5.0, 5.0, 8.0), kd=(4.0, 4.0, 5.0), ki=(2.0, 2.0, 6.0), kR=(400.0, 400.0, 60.0), kw=(50.0, 50.0, 10.0), max_tilt=25.0):
        self.max_tilt = max_tilt
        self.kp, self.kd, self.ki = torch.tensor(kp), torch.tensor(kd), torch.tensor(ki)
        self.kR, self.kw = torch.tensor(kR), torch.tensor(kw)

    def __call__(self, o):
        e, R, v, vref, w, integ = o[:, 0:3], o[:, 3:12].reshape(-1, 3, 3), o[:, 12:15], o[:, 15:18], o[:, 18:21] * 10, o[:, 21:24] * I_CLIP
        a = -self.kp * e - self.kd * (v - vref) - self.ki * integ
        a[:, 2] += G
        h = a[:, :2].norm(dim=-1, keepdim=True)
        hmax = math.tan(math.radians(self.max_tilt)) * a[:, 2:3].clamp(min=1.0)
        a = torch.cat([a[:, :2] * torch.clamp(hmax / h.clamp(min=1e-9), max=1.0), a[:, 2:3]], -1)   # tilt cap
        Fd = NOM['mass'] * a
        zb = Fd / Fd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        xc = torch.tensor([1.0, 0.0, 0.0]).expand_as(zb)
        yb = torch.cross(zb, xc, dim=-1)
        yb = yb / yb.norm(dim=-1, keepdim=True)
        xb = torch.cross(yb, zb, dim=-1)
        Rd = torch.stack([xb, yb, zb], -1)
        M = Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd
        eR = 0.5 * torch.stack([M[:, 2, 1], M[:, 0, 2], M[:, 1, 0]], -1)
        J = torch.tensor([NOM['jxy'], NOM['jxy'], NOM['jz']])
        tau = J * (-self.kR * eR - self.kw * w)
        T = (Fd * R[:, :, 2]).sum(-1)
        f = torch.cat([T[:, None], tau], -1) @ MIX_INV.T
        return (2 * f / FMAX - 1).clamp(-1, 1)
