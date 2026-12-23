"""Compare a trained MARLAS policy with the baselines, from the same start cells.

    python -m marlas.evaluate --run policies/grid_paper_30x30

Uses the training run's config (map, robots, steps). Writes eval.txt and eval_paths.png to --out.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from marlas import check_out_dir
from marlas.baselines import belief_greedy, greedy_policy, random_policy, run_episode
from marlas.metrics import coverage, discounted_return, pairwise_overlap
from marlas.policy import rollout
from marlas.run_baselines import ci95
from marlas.train import collect, make_world


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True, help='training output folder')
    ap.add_argument('--trials', type=int, default=40)
    ap.add_argument('--weights', default='policy.pt')
    ap.add_argument('--out', default='runs/paper_eval')
    args = ap.parse_args()

    run = Path(args.run)
    out = check_out_dir(args.out)
    cfg = json.loads((run / 'config.json').read_text())['cfg']
    weights = torch.load(run / args.weights)
    seeds = [50_000 + k for k in range(args.trials)]  # not used in training or its evaluations

    results = {}
    with get_context('spawn').Pool() as pool:
        episodes = pool.map(collect, [(cfg, weights, s, False) for s in seeds])
    results['MARLAS'] = [(r, paths) for _, _, _, r, paths, _ in episodes]
    # Fair greedy: same knowledge, same collision handling as a MARLAS robot.
    results['greedy (own beliefs)'] = []
    for s in seeds:
        env, team = make_world(cfg, s)
        rng = np.random.default_rng(s)
        *_, r = rollout(env, team, lambda f: belief_greedy(env, team, rng), rng, avoid=cfg['avoid'])
        results['greedy (own beliefs)'].append((r, env.paths))
    for name, policy in [('greedy (sees all)', greedy_policy), ('random', random_policy)]:
        results[name] = []
        for s in seeds:
            env, _ = make_world(cfg, s)  # same seed -> same start cells as the MARLAS episode
            results[name].append(run_episode(env, policy, np.random.default_rng(s)))
    prior = make_world(cfg, 0)[0].prior

    lines = [f"{cfg['robots']} robots, {cfg['size']}x{cfg['size']} map, {cfg['horizon']} steps, "
             f"{args.trials} trials from the same starts; weights {args.weights}",
             f'{"policy":<20} {"disc. reward":>16} {"overlap (cells)":>18} {"coverage":>16}']
    per_trial = {}
    for name, eps in results.items():
        disc = [discounted_return(r, cfg['gamma']).mean() for r, _ in eps]
        over = [pairwise_overlap(p) for _, p in eps]
        cov = [coverage(prior, p, cfg['horizon']) for _, p in eps]
        per_trial[name] = (np.array(disc), np.array(over))
        lines.append(f'{name:<20} {np.mean(disc):>9.3f} ± {ci95(disc):.3f} {np.mean(over):>11.1f} ± {ci95(over):.1f}'
                     f' {np.mean(cov):>9.3f} ± {ci95(cov):.3f}')
    # Same starts in every trial, so compare trial by trial (paired): tighter than the columns above.
    lines.append('\nMARLAS minus each baseline, paired over trials (95% CI):')
    m_disc, m_over = per_trial['MARLAS']
    for name, (disc, over) in per_trial.items():
        if name != 'MARLAS':
            d, o = m_disc - disc, m_over - over
            lines.append(f'  vs {name:<20} reward {d.mean():+.3f} ± {ci95(d):.3f}   overlap {o.mean():+.1f} ± {ci95(o):.1f}')
    text = '\n'.join(lines)
    print(text)
    (out / 'eval.txt').write_text(text + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    for ax, (name, eps) in zip(axes, results.items()):
        ax.imshow(prior, cmap='viridis', origin='lower')
        for p in eps[0][1]:
            p = np.array(p)
            ax.plot(p[:, 1], p[:, 0], lw=1.2)
            ax.plot(p[0, 1], p[0, 0], 'wo', ms=4)
        ax.set_title(f'{name}: first trial')
    fig.savefig(out / 'eval_paths.png', dpi=110, bbox_inches='tight')
    print(f'saved {out / "eval.txt"} and eval_paths.png')


if __name__ == '__main__':
    main()
