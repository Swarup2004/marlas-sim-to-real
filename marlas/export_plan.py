"""Plan MARLAS paths on the arena grid and save them as a plan file.

    python -m marlas.export_plan \
        --run policies/grid_paper_30x30 --out runs/plan_10x10.json

As in the paper's boat experiments, the whole plan is made offline and then flown. The
default grid is 10 x 10 cells of 0.2 m (2 m x 2 m) centred on the Lighthouse origin; rows run
along +x (to the right), columns along +y (forward). The communication radius is scaled
with the grid (paper: 10 cells on 30 x 30). A policy trained on another map size is used
outside the setting it was trained in; the file records that.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from marlas import PAPER, check_out_dir
from marlas.beliefs import TeamKnowledge
from marlas.env import SamplingEnv
from marlas.field import gmm_field
from marlas.metrics import coverage, discounted_return, pairwise_overlap
from marlas.policy import Policy, rollout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True, help='training output folder (policy.pt, config.json)')
    ap.add_argument('--out', required=True, help='plan file to write (.json)')
    ap.add_argument('--weights', default='policy.pt')
    ap.add_argument('--size', type=int, default=10, help='cells per side')
    ap.add_argument('--cell', type=float, default=0.2, help='cell side [m]')
    ap.add_argument('--robots', type=int, default=3)
    ap.add_argument('--steps', type=int, default=25, help='moves per robot (the budget)')
    ap.add_argument('--comm-radius', type=float, default=None, help='cells (default: scaled from the paper)')
    ap.add_argument('--field-seed', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0, help='start cells')
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out).expanduser().resolve()
    check_out_dir(out.parent)
    cfg = json.loads((run / 'config.json').read_text())['cfg']
    radius = args.comm_radius or PAPER['comm_radius'] * args.size / PAPER['map_size'][0]

    policy = Policy()
    policy.load_state_dict(torch.load(run / args.weights))
    field = gmm_field(args.size, args.size, rng=args.field_seed)
    env = SamplingEnv(field, n_robots=args.robots, horizon=args.steps, rng=args.seed)
    team = TeamKnowledge(env, comm_radius=radius, rng=args.seed)
    rng = np.random.default_rng(args.seed)
    _, _, mask, rewards = rollout(env, team, lambda f: policy.act(f, rng, sample=False), rng, avoid=cfg['avoid'])

    paths = [[list(map(int, p)) for p in path] for path in env.paths]
    summary = {
        'discounted_reward': float(discounted_return(rewards, PAPER['gamma']).mean()),
        'total_reward': float(rewards.sum()),
        'pairwise_overlap': pairwise_overlap(env.paths),
        'coverage': coverage(field, env.paths, args.steps),
        'override_moves': int((~mask).sum()),
    }
    trained = (cfg['size'], cfg['robots'], cfg['horizon'])
    plan = {
        'grid': {'rows': args.size, 'cols': args.size, 'cell_m': args.cell,
                 'frame': 'centred on the Lighthouse origin; rows along +x, columns along +y'},
        'field': np.round(field, 4).tolist(),
        'paths': paths,
        'robots': args.robots, 'steps': args.steps, 'comm_radius_cells': radius,
        'policy': {'run': args.run, 'weights': args.weights, 'trained_on': {'size': trained[0], 'robots': trained[1],
                                                                          'steps': trained[2]},
                   'outside_training_setting': trained != (args.size, args.robots, args.steps)},
        'seeds': {'field': args.field_seed, 'starts': args.seed},
        'simulated': summary,
    }
    out.write_text(json.dumps(plan, indent=1))
    print(f'{args.robots} robots, {args.size}x{args.size} cells of {args.cell} m, {args.steps} moves each')
    print(f'simulated: {summary}')
    if plan['policy']['outside_training_setting']:
        print(f'note: policy trained on {trained[0]}x{trained[0]}, {trained[1]} robots, {trained[2]} steps')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(field.T, cmap='viridis', origin='lower')
    for k, p in enumerate(paths):
        p = np.array(p)
        ax.plot(p[:, 0], p[:, 1], '-o', ms=3, lw=1.5, label=f'robot {k}')
        ax.plot(p[0, 0], p[0, 1], 'ws', ms=7)
    ax.set_xlabel('row (+x, right)')
    ax.set_ylabel('column (+y, forward)')
    ax.legend(fontsize=8)
    fig.savefig(out.with_suffix('.png'), dpi=110, bbox_inches='tight')
    print(f'saved {out} and {out.with_suffix(".png").name}')


if __name__ == '__main__':
    main()
