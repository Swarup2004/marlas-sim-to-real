"""Score real team flights against their plans: cells really visited, value collected, accuracy, spacing.

    python hardware/team_report.py 2026-11-09_175946 [more stamps] [--plan plans/x.json]

Reads flights/<stamp>_<drone>_team_r<k>.csv/.json. A drone counts as having visited a cell when the
position it held at the end of that step is inside the cell. Values use the plan's own map.
Positions are the drones' own Lighthouse estimates.
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os

import numpy as np


def load(stamp):
    """The flight logs of one team flight, one dict per drone, in the plan's order."""
    drones = []
    for path in sorted(glob.glob(f'flights/{stamp}_*_team_r*.csv')):
        if path.endswith('_motors.csv'):
            continue
        with open(path[:-4] + '.json') as f:
            meta = json.load(f)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        drones.append({
            'drone': meta['drone'].split('_team')[0],
            'robot': meta['params']['robot'],
            'plan': meta['params'].get('plan'),
            't': np.array([float(r['t']) for r in rows]),
            'pos': np.array([[float(r[a]) for a in 'xyz'] for r in rows]),
            'phase': [r['phase'] for r in rows],
        })
    return sorted(drones, key=lambda d: d['robot'])


def closest_pair(drones):
    """Smallest horizontal distance (m) between two drones while all of them were in the air."""
    # line the logs up on the moment of takeoff, then compare every 0.05 s
    t0 = [d['t'][d['phase'].index('takeoff')] if 'takeoff' in d['phase'] else 0 for d in drones]
    grid = np.arange(0, min(d['t'][-1] - t for d, t in zip(drones, t0)), 0.05)
    pos = [np.column_stack([np.interp(grid, d['t'] - t, d['pos'][:, a]) for a in range(3)])
           for d, t in zip(drones, t0)]
    in_air = np.min([p[:, 2] for p in pos], axis=0) > 0.2
    if len(pos) < 2 or not in_air.any():
        return float('nan')
    return min(np.linalg.norm(a[in_air, :2] - b[in_air, :2], axis=1).min() for a, b in itertools.combinations(pos, 2))


def score(stamp, plan_path=None):
    drones = load(stamp)
    if not drones:
        return None
    plan_path = plan_path or drones[0]['plan']
    with open(plan_path) as f:
        plan = json.load(f)
    rows, cols, cell_m = plan['grid']['rows'], plan['grid']['cols'], plan['grid']['cell_m']
    middle = (rows - 1) / 2
    field = np.array(plan['field'])

    planned = {tuple(c) for path in plan['paths'] for c in path}
    visited, errors = set(), []
    for d in drones:
        for k, cell in enumerate(plan['paths'][d['robot']]):
            samples = [i for i, p in enumerate(d['phase']) if p == f'cell {k}']
            if not samples:
                continue                                    # it never got to this step
            x, y = d['pos'][samples[-1], :2]
            errors.append(math.dist((x, y), ((cell[0] - middle) * cell_m, (cell[1] - middle) * cell_m)))
            real = (int(round(x / cell_m + middle)), int(round(y / cell_m + middle)))
            if 0 <= real[0] < rows and 0 <= real[1] < cols:
                visited.add(real)
    steps = sum(len(p) for p in plan['paths'])
    return {
        'stamp': stamp,
        'method': plan.get('method', os.path.basename(plan_path)),
        'map': plan.get('map', '').replace('unseen ', ''),   # old label, see docs/07_results.md
        'steps': f'{len(errors)}/{steps}',
        'cells': len(visited),
        'planned_value': 100 * float(sum(field[c] for c in planned) / field.sum()),
        'real_value': 100 * float(sum(field[c] for c in visited) / field.sum()),
        'err_mean_cm': 100 * float(np.mean(errors)) if errors else float('nan'),
        'err_worst_cm': 100 * float(np.max(errors)) if errors else float('nan'),
        'closest_cm': 100 * closest_pair(drones),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stamps', nargs='+')
    ap.add_argument('--plan', help='use this plan instead of the one named in the log')
    args = ap.parse_args()
    rows = [r for r in (score(s, args.plan) for s in args.stamps) if r]
    if not rows:
        raise SystemExit('No flight logs found for that date and time in flights/.')
    print(' | '.join(rows[0]))
    for r in rows:
        print(' | '.join(f'{v:.1f}' if isinstance(v, float) else str(v) for v in r.values()))


if __name__ == '__main__':
    main()
