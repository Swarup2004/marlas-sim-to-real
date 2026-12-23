"""How close do the drones get? Runs 6 and 7 and the hand-made rule on 2000 new maps,
without and with the safety shield of the flight script.

    python -m level1.spacing_test --out runs/spacing        # about 1 minute

This answers "how does the policy know to keep its distance": see docs/03_keeping_apart.md.
"""
import argparse
import json

import numpy as np

from level1.baselines import Greedy, run
from level1.evaluate import Learned
from level1.train import load
from level1.world import World, hot_map
from marlas import check_out_dir

MAPS = range(30_000, 32_000)        # not used for training, validation or the test table


def measure(controller, maps, shielded, seed=11):
    world = World(len(maps), seed, target=True, shielded=shielded)
    score, sep = run(world, controller, [hot_map(m) for m in maps])
    return {
        'score': float(score.mean()),
        'maps': len(maps),
        'maps_under_35_cm': int((sep < 0.35).sum()),
        'maps_under_20_cm': int((sep < 0.20).sum()),
        'closest_m': float(sep.min()),
        'median_closest_m': float(np.median(sep)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='runs/spacing')
    args = ap.parse_args()
    out = check_out_dir(args.out)
    controllers = {
        'hand-made rule (what run 7 copied)': Greedy(),
        'run 6': Learned(load('policies/level1_run6')[0]),
        'run 7': Learned(load('policies/level1_run7')[0]),
    }
    results = {}
    print('2000 new maps, 15 s                          value   maps < 35 cm   maps < 20 cm   closest')
    for name, controller in controllers.items():
        for shielded in (False, True):
            label = name + (' + shield' if shielded else '')
            r = results[label] = measure(controller, MAPS, shielded)
            print(f"{label:<43} {100 * r['score']:5.1f}%   {r['maps_under_35_cm']:12d}   {r['maps_under_20_cm']:12d}   "
                  f"{100 * r['closest_m']:5.1f} cm", flush=True)
    (out / 'spacing.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
