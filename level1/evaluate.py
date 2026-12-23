"""Compare the level 1 policy with the grid methods and the hand-made rule on the 200 test maps.

    python -m level1.evaluate --run policies/level1_run7 --out runs/level1_eval
    python -m level1.evaluate --run policies/level1_run6 --out runs/level1_run6_eval

The same random drones and maps are used for every method. The first three test maps are A, B and C,
the ones we flew on 10 November. Writes results.json, RESULTS.md and paths_ABC.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from level1.baselines import Greedy, GridFollower, plan_value, run  # noqa: E402
from level1.train import load  # noqa: E402
from level1.world import N, P, World, hot_map  # noqa: E402
from marlas import check_out_dir  # noqa: E402

TEST = list(range(20_000, 20_200))
PLANS = Path(__file__).parent / 'grid_plans_test_maps.json'      # made by level1.grid_plans
COLOURS = ['#2a78d6', '#eb6834', '#1baf7a']


class Learned:
    def __init__(self, net):
        self.net = net

    def __call__(self, world):
        return self.net.act(world.obs())


def stats(score, sep):
    return dict(mean=float(score.mean()), A=float(score[0]), B=float(score[1]), C=float(score[2]),
                min_sep=float(sep.min()), close_maps=int((sep < P['min_gap']).sum()))


def compare(net, target, seed=7):
    """All methods at 15 s and 10 s of flying. Also returns the policy's tracks on maps A, B, C."""
    plans = json.loads(PLANS.read_text())
    fields = [hot_map(s) for s in TEST]
    methods = {
        'Learned policy (level 1)': lambda: Learned(net),
        'MARLAS grid plan, flown': lambda: GridFollower(plans['marlas']),
        'Simple rule grid plan, flown': lambda: GridFollower(plans['simple']),
        'Hand-made: head for best nearby square': Greedy,
    }
    results, tracks = {}, None
    for seconds in (15.0, 10.0):
        table = {}
        for name, make in methods.items():
            learned = name.startswith('Learned')
            world = World(len(fields), seed, True, dict(horizon_s=seconds), target=target and learned)
            table[name] = stats(*run(world, make(), fields))
            if learned and tracks is None:
                tracks = np.stack(world.track)[:, :3]
        results[f'{seconds:.0f} s'] = table
    results['grid plan value if flown exactly'] = {
        k: float(np.mean([plan_value(f, p) for f, p in zip(fields, plans[k])])) for k in ('marlas', 'simple')}
    world = World(len(fields), seed, False, target=target)
    results['15 s, no randomisation, learned'] = stats(*run(world, Learned(net), fields))
    return results, tracks


def write_table(results, path):
    lines = ['# Level 1 results (simulation, randomised drones)', '',
             'Share of the map value collected on 200 unseen maps. A, B, C are the maps flown on 10 November.', '']
    for seconds in ('15 s', '10 s'):
        lines += [f'## Flight time {seconds}', '',
                  f'| Method | Mean | A | B | C | Closest pair (m) | Maps with a pass under {P["min_gap"]} m |',
                  '|---|---|---|---|---|---|---|']
        for name, v in results[seconds].items():
            shares = ' | '.join(f'{100 * v[k]:.1f}%' for k in ('mean', 'A', 'B', 'C'))
            lines.append(f"| {name} | {shares} | {v['min_sep']:.2f} | {v['close_maps']} |")
        lines.append('')
    lines.append('The grid plans have 5 moves. A flown plan can collect more than its own cells, '
                 'because the drones cross other cells on the way.')
    path.write_text('\n'.join(lines) + '\n')


def plot_tracks(results, tracks, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor='white')
    for k, (ax, name) in enumerate(zip(axes, 'ABC')):
        ax.imshow(hot_map(TEST[k]).T, origin='lower', extent=[-1.25, 1.25, -1.25, 1.25], cmap='Purples', vmin=0, vmax=1.3)
        for v in np.arange(-1.25, 1.26, 0.5):
            ax.axvline(v, color='white', lw=2)
            ax.axhline(v, color='white', lw=2)
        for i in range(N):
            xy = tracks[:, k, i]
            ax.plot(xy[:, 0], xy[:, 1], color=COLOURS[i], lw=2.5)
            ax.plot(*xy[0], 's', color=COLOURS[i], ms=10, mec='white')
            ax.plot(*xy[-1], 'o', color=COLOURS[i], ms=9, mec='white')
        ax.set_title(f"Map {name}: {100 * results['15 s']['Learned policy (level 1)'][name]:.0f}%", loc='left')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default='policies/level1_run7')
    ap.add_argument('--out', default='runs/level1_eval')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    out = check_out_dir(args.out)
    net, target = load(args.run)
    results, tracks = compare(net, target, args.seed)
    (out / 'results.json').write_text(json.dumps(results, indent=1))
    write_table(results, out / 'RESULTS.md')
    plot_tracks(results, tracks, out / 'paths_ABC.png')
    print((out / 'RESULTS.md').read_text())


if __name__ == '__main__':
    main()
