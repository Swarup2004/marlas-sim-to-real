"""Line-by-line Python copy of firmware/level3/app/src/l3_controller.c (observation, network, forces), float32.

Used to check the C logic against level3.sim (tests/test_level3_onboard.py) and by level3_fly.py --dry-run.
Keep the two in step: any change to the C file must be made here too.
"""
import math
import numpy as np

F32 = np.float32


class Onboard:
    def __init__(self, npz, yaw_deg=90.0, max_err=0.30, max_tilt=35.0):
        z = np.load(npz)
        self.W = [(z[f'w{i}'].astype(F32), z[f'b{i}'].astype(F32)) for i in range(3)]
        (self.CTRL_DT, self.FMAX, self.ARM, self.KQ, self.E_CLIP, self.I_CLIP, k) = [float(v) for v in z['consts']]
        self.K = int(k)
        self.yaw, self.max_err, self.max_tilt = yaw_deg, max_err, max_tilt
        self.active, self.trip = False, 0

    def hover_action(self, pid_thrust):
        x = min(max(pid_thrust / 65535.0, 0.0), 1.0)
        f = 0.091492681 * x * x + 0.067673604 * x
        return min(max(2 * f / self.FMAX - 1, -1.0), 1.0)

    def obs(self, pos, vel, quat_wxyz, gyro_deg, sp_pos, sp_vel):
        c, s = math.cos(-math.radians(self.yaw)), math.sin(-math.radians(self.yaw))
        e = np.asarray(pos, F32) - np.asarray(sp_pos, F32)
        qw, qx, qy, qz = quat_wxyz
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                      [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                      [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]], F32)
        rot = lambda v: np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], F32)
        eh = rot(e)
        Rh = np.stack([c * R[0] - s * R[1], s * R[0] + c * R[1], R[2]])
        w = np.radians(np.asarray(gyro_deg, F32))
        self.integ = np.clip(self.integ + eh * self.CTRL_DT, -self.I_CLIP, self.I_CLIP)
        return np.concatenate([np.clip(eh, -self.E_CLIP, self.E_CLIP), Rh.ravel(), rot(vel), rot(sp_vel), w / 10.0,
                               self.integ / self.I_CLIP, self.hist.ravel()]).astype(F32), R, float(np.linalg.norm(e))

    def start(self, pid_thrust):
        self.hist = np.full((self.K, 4), self.hover_action(pid_thrust), F32)
        self.integ = np.zeros(3, F32)
        self.active = True

    def step(self, pos, vel, quat_wxyz, gyro_deg, sp_pos, sp_vel):
        """Returns per-motor forces (N), or None if it hands back to the PID (self.trip says why)."""
        o, R, dist = self.obs(pos, vel, quat_wxyz, gyro_deg, sp_pos, sp_vel)
        if dist > self.max_err:
            self.trip = 1
        elif R[2, 2] < math.cos(math.radians(self.max_tilt)):
            self.trip = 2
        elif np.sum(np.radians(gyro_deg) ** 2) > 400:
            self.trip = 3
        if self.trip:
            self.active = False
            return None
        h = o
        for w, b in self.W:
            h = np.tanh(w @ h + b).astype(F32)
        if np.any(np.isnan(h)):
            self.trip = 4
            self.active = False
            return None
        self.hist = np.vstack([np.clip(h, -1, 1), self.hist[:-1]])
        return (self.hist[0] + 1) * 0.5 * self.FMAX
