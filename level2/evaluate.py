"""Compare level 2 policies with a hand-tuned PID in the level 2 simulator.

    python -m level2.evaluate --runs policies/level2_run4 --out runs/level2_eval

(The PID here is a comparison controller inside the simulator. It is not the firmware's PID.)

Tests, with the same random drones for every controller:
  random  a new random goal every 0.5 s, as in training, 2048 drones, 10 s
  hover   hold one point for 10 s
  square  the 0.5 m square of hardware/level2_fly.py at 0.2 m/s
  level1  the goals that the level 1 policy picks on maps A, B, C (15 s, 0.3 m/s)
  stress  random goals, with one setting fixed at the edge of the training range or past it
"""
import argparse
import json

import torch

from level1.train import load as load_level1
from level1.world import World, hot_map
from level2.sim import PID, RAND, Quad
from level2.train import Net, evaluate, fly, new_goal_every_half_second
from marlas import check_out_dir

DRONES = 512
SQUARE = [(0.25, 0), (0.25, 0.25), (-0.25, 0.25), (-0.25, -0.25), (0.25, -0.25), (0, 0)]
STRESS = [('hover', 0.80), ('hover', 0.55), ('act_delay', 3), ('att_tau', 0.12), ('motor_tau', 0.06), ('wind', 0.15),
          ('vel_noise', 0.05), ('tilt_bias', 0.03),
          ('hover', 0.85), ('act_delay', 5), ('att_tau', 0.18)]


def fly_from(controller, start, steps, seed, vmax, before_step=None):
    """A test that begins exactly at the start points, standing still."""
    quad = Quad(len(start), seed)
    quad.reset(start=start)
    quad.p[:] = start
    quad.v[:] = 0
    quad.vmax[:] = vmax
    return fly(quad, controller, steps, before_step)


def hover_test(controller):
    start = torch.tensor([0.0, 0.0, 0.5]).expand(DRONES, 3).clone()
    return fly_from(controller, start, 500, 7, 0.2)


def square_test(controller):
    start = torch.tensor([0.0, 0.0, 0.5]).expand(DRONES, 3).clone()

    def next_corner(s, quad):
        k, rest = divmod(s - 100, 150)              # wait 2 s, then a new corner every 3 s
        if s >= 100 and rest == 0 and k < len(SQUARE):
            quad.set_goals(start + torch.tensor([*SQUARE[k], 0.0]))
    return fly_from(controller, start, 1050, 8, 0.2, next_corner)


def level1_goals(run):
    """The target points of the level 1 policy on maps A, B, C: (30 decisions, 9 drones, 2)."""
    net, target = load_level1(run)
    world = World(3, 0, False, target=target)
    obs = world.reset([hot_map(s) for s in (20000, 20001, 20002)])
    goals, done = [], False
    while not done:
        obs, _, done = world.step(net.act(obs))
        goals.append(torch.tensor(world.goal, dtype=torch.float32).reshape(9, 2))
    return torch.stack(goals)


def level1_test(controller, run, repeats=50):
    goals = level1_goals(run).repeat(1, repeats, 1)
    start = torch.tensor([[-1.0, 0, 0.5], [0, 0, 0.5], [1.0, 0, 0.5]]).repeat(3 * repeats, 1)
    height = torch.full((len(start), 1), 0.5)

    def next_goal(s, quad):
        if s % 25 == 0:
            quad.set_goals(torch.cat([goals[min(s // 25, len(goals) - 1)], height], -1))
    return fly_from(controller, start, 750, 9, 0.3, next_goal)


def stress_test(controller, key, value):
    quad = Quad(1024, 77)
    quad.reset(fixed={key: value})
    return fly(quad, controller, quad.T, new_goal_every_half_second)


def table(results, columns, pick):
    lines = ['| Controller | ' + ' | '.join(columns) + ' |', '|---|' + '---|' * len(columns)]
    for name, r in results.items():
        cells = [f"{100 * pick(r)[c]['crash']:.1f}% / {100 * pick(r)[c]['rms']:.1f} cm" for c in columns]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def ranges(rand):
    return 'Training ranges: ' + ', '.join(f'{k} {lo}-{hi}' for k, (lo, hi) in rand.items()) + '.'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', default=['policies/level2_run4'])
    ap.add_argument('--level1', default='policies/level1_run7')
    ap.add_argument('--out', default='runs/level2_eval')
    ap.add_argument('--quick', action='store_true', help='leave out the stress tests')
    args = ap.parse_args()
    out = check_out_dir(args.out)
    torch.set_num_threads(4)

    controllers = {'Hand-tuned PID': PID(kiz=6.0)}
    for run in args.runs:
        net = Net()
        net.load_state_dict(torch.load(f'{run}/policy.pt'))
        controllers[f'Learned ({run})'] = net.act

    results = {}
    for name, c in controllers.items():
        results[name] = {
            'random': evaluate(c),
            'random_no_randomisation': evaluate(c, randomise=False),
            'hover': hover_test(c),
            'square': square_test(c),
            'level1': level1_test(c, args.level1),
        }
        if not args.quick:
            results[name]['stress'] = {f'{k}={v}': stress_test(c, k, v) for k, v in STRESS}
        print('tested', name, flush=True)

    (out / 'results.json').write_text(json.dumps(results, indent=1))
    lines = ['# Level 2 results (simulation, randomised drones)', '',
             'Crash share / mean tracking error of the moving target point.', '']
    lines += table(results, ['random', 'random_no_randomisation', 'hover', 'square', 'level1'], lambda r: r)
    if not args.quick:
        lines += ['## Stress: one setting at the edge of the training range or past it', '']
        lines += table(results, [f'{k}={v}' for k, v in STRESS], lambda r: r['stress'])
    lines.append(ranges(RAND))
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
