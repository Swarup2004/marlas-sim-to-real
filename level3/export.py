"""Save the policy part of a level 3 run as policy.npz (for the checks and dry runs in Python)
and as l3_weights.h (a C header that is compiled into the firmware).

    python -m level3.export runs/level3
"""
import sys

import numpy as np
import torch

from level3 import sim


def c_array(name, a):
    if a.ndim == 1:
        return f'static const float {name}[{a.shape[0]}] = {{' + ', '.join(f'{v:.9g}f' for v in a) + '};\n'
    rows = ',\n  '.join('{' + ', '.join(f'{v:.9g}f' for v in r) + '}' for r in a)
    return f'static const float {name}[{a.shape[0]}][{a.shape[1]}] = {{\n  {rows}}};\n'


def header(layers, source):
    lines = [f'/* made by level3/export.py from {source}, do not edit */',
             '#pragma once',
             f'#define L3_OBS {sim.OBS_DIM}',
             f'#define L3_H {layers[0][0].shape[0]}',
             f'#define L3_ACT {sim.ACT_DIM}',
             f'#define L3_K_HIST {sim.K_HIST}']
    for name in ('CTRL_DT', 'FMAX', 'ARM', 'KQ', 'E_CLIP', 'I_CLIP'):
        lines.append(f'#define L3_{name} {getattr(sim, name):.9g}f')
    lines += ['#define L3_PWM_A 0.091492681f', '#define L3_PWM_B 0.067673604f']      # firmware thrust curve
    text = '\n'.join(lines) + '\n'
    for i, (w, b) in enumerate(layers):
        text += c_array(f'l3_w{i}', w) + c_array(f'l3_b{i}', b)
    return text


def export(folder):
    weights = torch.load(f'{folder}/policy.pt')
    layers = [(weights[f'pi.{k}.weight'].numpy(), weights[f'pi.{k}.bias'].numpy()) for k in (0, 2, 4)]
    assert layers[0][0].shape[1] == sim.OBS_DIM
    arrays = {'consts': np.array([sim.CTRL_DT, sim.FMAX, sim.ARM, sim.KQ, sim.E_CLIP, sim.I_CLIP, sim.K_HIST])}
    for i, (w, b) in enumerate(layers):
        arrays[f'w{i}'] = w
        arrays[f'b{i}'] = b
    np.savez(f'{folder}/policy.npz', **arrays)
    with open(f'{folder}/l3_weights.h', 'w') as f:
        f.write(header(layers, f'{folder}/policy.pt'))


if __name__ == '__main__':
    export(sys.argv[1])
    print(f'wrote {sys.argv[1]}/policy.npz and l3_weights.h')
