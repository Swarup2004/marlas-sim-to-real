"""The Python copy of the C controller must see and do the same as the simulator."""
import math
from pathlib import Path

import numpy as np
import torch

from level3.export import header
from level3.onboard import Onboard
from level3.sim import FMAX, MIX, Quad, axis_angle_q, qmul

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / 'policies/level3_run14'


def test_observation_is_the_same_as_in_the_simulator():
    quad = Quad(64, 3)
    quad.reset()
    quad.par['obs_delay'][:] = 0
    for key in ('pos_noise', 'vel_noise', 'gyro_noise', 'att_noise'):
        quad.par[key][:] = 0
    quad.gbias[:] = 0
    hover = quad.hover_action(torch.arange(64))[:, None]
    for s in range(30):                              # fly a bit first
        if s % 10 == 0:
            quad.random_goals(torch.ones(64, dtype=torch.bool))
        quad.step(torch.rand(64, 4) * 0.2 - 0.1 + hover)
    expected = quad._obs_now().numpy()

    # on the drone the nose points along +y, so turn the whole world by 90 degrees
    yaw = math.radians(90)
    turn = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    turn_q = axis_angle_q(torch.tensor([[0.0, 0, 1]]), torch.tensor([yaw]))[0]
    drone = Onboard(RUN / 'policy.npz')
    for i in range(64):
        drone.hist = quad.ahist[i].numpy().astype(np.float32)
        # obs() adds this step's error to the integral, so give it the integral from before
        drone.integ = (quad.integ[i].numpy() - (quad.p[i] - quad.ref[i]).numpy() * 0.01).astype(np.float32)
        obs, _, _ = drone.obs(turn @ quad.p[i].numpy(), turn @ quad.v[i].numpy(), qmul(turn_q, quad.q[i]).numpy(),
                              np.degrees(quad.w[i].numpy()), turn @ quad.ref[i].numpy(), turn @ quad.vref[i].numpy())
        assert np.abs(obs - expected[i]).max() < 1e-4


def test_motor_forces_survive_the_firmware_mixer():
    # forces -> thrust and torques (what we send) -> the firmware's mixer -> the same forces
    f = np.random.default_rng(0).random(4) * FMAX
    thrust, tx, ty, tz = MIX.numpy() @ f
    a, k = 4 * 0.707106781 * 0.046, 4 * 0.005964552
    motors = [thrust / 4 - tx / a - ty / a - tz / k, thrust / 4 - tx / a + ty / a + tz / k,
              thrust / 4 + tx / a + ty / a - tz / k, thrust / 4 + tx / a - ty / a + tz / k]
    assert np.allclose(motors, f, atol=1e-7)


def test_c_header_belongs_to_the_policy_file():
    weights = torch.load(RUN / 'policy.pt')
    layers = [(weights[f'pi.{k}.weight'].numpy(), weights[f'pi.{k}.bias'].numpy()) for k in (0, 2, 4)]
    new = header(layers, 'x').split('\n', 1)[1]
    assert (RUN / 'l3_weights.h').read_text().split('\n', 1)[1] == new
