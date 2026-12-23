"""Compare level 3 (motor level) policies with a geometric controller in the level 3 simulator.

    python -m level3.evaluate --runs policies/level3_run14 --out runs/level3_eval

Tests, with the same random drones for every controller:
  random  a new random goal every 0.5 s, the target can change its velocity instantly (hard), 10 s
  smooth  the same, but the target accelerates at most 1-4 m/s^2. The real go_to path is smooth like this
  hover   hold one point for 10 s
  square  the 0.5 m square of hardware/level3_fly.py at 0.2 m/s
  stress  one setting fixed at the edge of the training range or past it, for random and for smooth
"""
import argparse
import json

import torch

from level2 import train
from level2.evaluate import SQUARE, ranges, table
from level3 import sim
from level3.sim import PID, RAND, Quad
from marlas import check_out_dir

DRONES = 512
STRESS = [('mass', 0.040), ('gain', 0.75), ('motor_tau', 0.05), ('act_delay', 1), ('obs_delay', 2), ('com', 0.002),
          ('wind', 0.15), ('gyro_bias', 0.02), ('act_delay', 2), ('obs_delay', 4),
          ('gain', 0.70), ('motor_tau', 0.07), ('act_delay', 3), ('obs_delay', 6), ('com', 0.004)]
STRESS_SMOOTH = [('act_delay', 1), ('act_delay', 2), ('act_delay', 3), ('obs_delay', 2), ('obs_delay', 4),
                 ('obs_delay', 6), ('motor_tau', 0.07), ('gain', 0.70), ('com', 0.004)]


def hover_test(controller):
    quad = Quad(DRONES, 7)
    quad.reset(start=torch.tensor([0.0, 0.0, 0.5]).expand(DRONES, 3))
    quad.vmax[:] = 0.2
    return train.fly(quad, controller, 1000)


def square_test(controller):
    start = torch.tensor([0.0, 0.0, 0.5]).expand(DRONES, 3)
    quad = Quad(DRONES, 8)
    quad.reset(start=start)
    quad.vmax[:] = 0.2

    def next_corner(s, q):
        k, rest = divmod(s - 200, 300)              # wait 2 s, then a new corner every 3 s
        if s >= 200 and rest == 0 and k < len(SQUARE):
            q.set_goals(start + torch.tensor([*SQUARE[k], 0.0]))
    return train.fly(quad, controller, 2100, next_corner)


def stress_test(controller, key, value, seed):
    quad = Quad(1024, seed)
    quad.reset(fixed={key: value})
    quad.vmax[:] = 0.3
    return train.fly(quad, controller, 1000, train.new_goal_every_half_second)


def run_tests(controller, stress=True):
    r = {
        'random': train.evaluate(controller),
        'random_no_randomisation': train.evaluate(controller, randomise=False),
        'hover': hover_test(controller),
        'square': square_test(controller),
    }
    if stress:
        r['stress'] = {f'{k}={v}': stress_test(controller, k, v, 77) for k, v in STRESS}
    sim.REF_AMAX = (1.0, 4.0)
    r['smooth'] = train.evaluate(controller, seed=124)
    if stress:
        r['stress_smooth'] = {f'{k}={v}': stress_test(controller, k, v, 78) for k, v in STRESS_SMOOTH}
    sim.REF_AMAX = None
    return r


def load(run):
    net = train.Net(obs_dim=sim.OBS_DIM, act_dim=sim.ACT_DIM)
    net.load_state_dict(torch.load(f'{run}/policy.pt'))
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', default=['policies/level3_run14'])
    ap.add_argument('--out', default='runs/level3_eval')
    ap.add_argument('--quick', action='store_true', help='leave out the stress tests')
    args = ap.parse_args()
    out = check_out_dir(args.out)
    train.use('level3')
    torch.set_num_threads(5)

    controllers = {'Geometric controller': PID()}
    for run in args.runs:
        controllers[f'Learned ({run})'] = load(run).act
    results = {}
    for name, c in controllers.items():
        results[name] = run_tests(c, stress=not args.quick)
        print('tested', name, flush=True)

    (out / 'results.json').write_text(json.dumps(results, indent=1))
    lines = ['# Level 3 results (motor level simulation, randomised drones)', '',
             'Crash share / mean tracking error of the moving target point. '
             'Leaving the limits where the drone hands back to its PID counts as a crash.', '']
    lines += table(results, ['random', 'random_no_randomisation', 'smooth', 'hover', 'square'], lambda r: r)
    if not args.quick:
        lines += ['## Stress, random goals', '']
        lines += table(results, [f'{k}={v}' for k, v in STRESS], lambda r: r['stress'])
        lines += ['## Stress, smooth target', '']
        lines += table(results, [f'{k}={v}' for k, v in STRESS_SMOOTH], lambda r: r['stress_smooth'])
    lines.append(ranges(RAND))
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
