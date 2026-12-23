"""Save the policy part of a level 1 run as plain numpy weights, so the flight laptop needs no torch.

    python -m level1.export runs/run7
"""
import json
import sys

import numpy as np
import torch


def export(folder):
    weights = torch.load(f'{folder}/policy.pt')
    with open(f'{folder}/config.json') as f:
        arrays = {'target': np.array(json.load(f)['target'])}
    for i, layer in enumerate((0, 2, 4)):             # the three linear layers (1 and 3 are the tanh)
        arrays[f'w{i}'] = weights[f'pi.{layer}.weight'].numpy()
        arrays[f'b{i}'] = weights[f'pi.{layer}.bias'].numpy()
    np.savez(f'{folder}/policy.npz', **arrays)
    return f'{folder}/policy.npz'


if __name__ == '__main__':
    print('wrote', export(sys.argv[1]))
