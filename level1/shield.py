"""Safety filter behind the policy: it changes the velocity command, not the policy.

If two drones are closer than SHIELD_M, the part of each velocity that points at the other drone is removed.
Moving away or sideways is still allowed. This is a simple relative of a control barrier function (CBF)
filter, see docs/03_keeping_apart.md. Used by hardware/level1_fly.py and level1/spacing_test.py.
"""
import numpy as np

SHIELD_M = 0.40


def shield(pos, vel, limit=SHIELD_M):
    """pos, vel: (..., drones, 2) in metres and m/s. Returns the allowed velocities."""
    v = np.array(vel, float)
    n = v.shape[-2]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[..., j, :] - pos[..., i, :]
            r = np.linalg.norm(d, axis=-1, keepdims=True)
            towards = d / np.maximum(r, 1e-6)
            closing = (v[..., i, :] * towards).sum(-1, keepdims=True)
            v[..., i, :] -= np.where((r < limit) & (closing > 0), closing, 0) * towards
    return v
