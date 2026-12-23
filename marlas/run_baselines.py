"""Run the baselines on the sampling grid and print the paper's metrics.

    python -m marlas.run_baselines

Writes only to --out.
"""
import argparse

import numpy as np

from marlas import ASSUMPTIONS, PAPER, check_out_dir
from marlas.baselines import greedy_policy, random_policy, run_episode
from marlas.env import SamplingEnv
from marlas.field import gmm_field
from marlas.metrics import coverage, discounted_return, pairwise_overlap


def ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--robots', type=int, default=PAPER['n_robots'])
    ap.add_argument('--size', type=int, default=PAPER['map_size'][0])
    ap.add_argument('--horizon', type=int, default=PAPER['horizon'])
    ap.add_argument('--trials', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/baselines')
    args = ap.parse_args()

    out = check_out_dir(args.out)

    field = gmm_field(args.size, args.size, rng=args.seed)  # one map for all trials, as in training
    print(f'{args.robots} robots, {args.size}x{args.size} map, {args.horizon} steps, {args.trials} trials')
    print(f'assumptions: {ASSUMPTIONS}\n')
    print(f'{"policy":<8} {"disc. reward":>16} {"overlap (cells)":>18} {"coverage":>14}')
    examples = {}
    for name, policy in [('random', random_policy), ('greedy', greedy_policy)]:
        env = SamplingEnv(field, n_robots=args.robots, horizon=args.horizon, rng=args.seed)
        rng = np.random.default_rng(args.seed)
        disc, over, cov = [], [], []
        for _ in range(args.trials):
            rewards, paths = run_episode(env, policy, rng)
            disc.append(discounted_return(rewards, PAPER['gamma']).mean())
            over.append(pairwise_overlap(paths))
            cov.append(coverage(field, paths, args.horizon))
        examples[name] = paths
        print(f'{name:<8} {np.mean(disc):>9.3f} ± {ci95(disc):.3f} {np.mean(over):>11.1f} ± {ci95(over):.1f}'
              f' {np.mean(cov):>8.3f} ± {ci95(cov):.3f}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 5))
    for ax, (name, paths) in zip(axes, examples.items()):
        ax.imshow(field, cmap='viridis', origin='lower')
        for p in paths:
            p = np.array(p)
            ax.plot(p[:, 1], p[:, 0], lw=1.2)
            ax.plot(p[0, 1], p[0, 0], 'wo', ms=4)
        ax.set_title(f'{name}: last trial')
    png = out / 'baselines_paths.png'
    fig.savefig(png, dpi=110, bbox_inches='tight')
    print(f'\nsaved {png}')


if __name__ == '__main__':
    main()
