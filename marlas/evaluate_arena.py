"""Compare the 5 x 5 policy with the simple rule and with random moves.

    python -m marlas.evaluate_arena                  # 2000 new maps
    python -m marlas.evaluate_arena --maps first200  # the 200 maps of the first comparison

Value = value collected / best possible (the 18 best cells of the map).
The simple rule always goes to the neighbour cell with the highest value.
"""
import argparse
from multiprocessing import get_context

import numpy as np
import torch

from marlas.arena import NEW_MAPS, TEST_MAPS, NetworkChooser, RandomMoves, SimpleRule, run_episode
from marlas.field import hot_map
from marlas.policy import Policy

WORKERS = 4


def ci95(v):
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def fly_maps(job):
    """One method on some maps: rows of (value, 1 if the run ended early)."""
    method, policy_path, maps, retry = job
    torch.set_num_threads(1)
    if method == 'MARLAS':
        net = Policy()
        net.load_state_dict(torch.load(policy_path))
        chooser = NetworkChooser(net)
    elif method == 'Simple rule':
        chooser = SimpleRule()
    else:
        return [(np.mean([run_episode(hot_map(m), RandomMoves(), seed=s)['value'] for s in range(5)]), 0) for m in maps]
    runs = [run_episode(hot_map(m), chooser, retry=retry) for m in maps]
    return [(r['value'], r['boxed_in']) for r in runs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--policy', default='policies/grid_flown/policy.pt')
    ap.add_argument('--maps', default='new', choices=['new', 'first200'])
    args = ap.parse_args()
    maps = NEW_MAPS if args.maps == 'new' else TEST_MAPS

    with get_context('spawn').Pool(WORKERS) as pool:
        def fly(method, retry):
            parts = pool.map(fly_maps, [(method, args.policy, maps[k::WORKERS], retry) for k in range(WORKERS)])
            table = np.zeros((len(maps), 2))
            for k, part in enumerate(parts):
                table[k::WORKERS] = part
            return table[:, 0], int(table[:, 1].sum())

        print(f'5 moves, {len(maps)} maps ({maps[0]} to {maps[-1]}), value as a share of the best possible (top 18 cells)')
        for retry in (True, False):
            print('\nif a drone has no safe move:', 'try another order first (as in flight)' if retry else 'the run ends')
            values = {}
            for name in ('MARLAS', 'Simple rule'):
                values[name], early = fly(name, retry)
                v = values[name]
                print(f'  {name:<12} {100 * v.mean():5.1f}% +- {100 * ci95(v):.1f}   runs that ended early: {early}')
            diff = values['MARLAS'] - values['Simple rule']
            print(f'  MARLAS minus simple rule: {100 * diff.mean():+.1f} +- {100 * ci95(diff):.1f} points, '
                  f'better on {(diff > 1e-9).sum()}, worse on {(diff < -1e-9).sum()} maps')
        v, _ = fly('Random moves', False)
        print(f'\n  Random moves {100 * v.mean():5.1f}% +- {100 * ci95(v):.1f}')


if __name__ == '__main__':
    main()
