"""Save the policy part of a level 2 run as plain numpy weights for hardware/level2_fly.py.

    python -m level2.export runs/level2

The simulator settings go into the file too. The flight script refuses a policy trained with other settings.
"""
import sys

import numpy as np
import torch

from level2 import sim


def export(folder):
    weights = torch.load(f'{folder}/policy.pt')
    arrays = {'consts': np.array([sim.CTRL_DT, sim.TILT_MAX, sim.U_NOM, sim.U_RANGE, sim.E_CLIP, sim.I_CLIP, sim.K_HIST])}
    for i, layer in enumerate((0, 2, 4)):
        arrays[f'w{i}'] = weights[f'pi.{layer}.weight'].numpy()
        arrays[f'b{i}'] = weights[f'pi.{layer}.bias'].numpy()
    np.savez(f'{folder}/policy.npz', **arrays)
    return f'{folder}/policy.npz'


if __name__ == '__main__':
    print('wrote', export(sys.argv[1]))
