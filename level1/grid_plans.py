"""Grid paths of the flown MARLAS policy and the simple rule on the 200 test maps.
level1.evaluate flies these in the continuous simulator to compare with the learned policy.

    python -m level1.grid_plans --out runs/grid_plans.json
"""
import argparse
import json

import torch

from marlas.arena import TEST_MAPS, NetworkChooser, SimpleRule, run_episode
from marlas.field import hot_map
from marlas.policy import Policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default='policies/grid_flown/policy.pt')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    net = Policy()
    net.load_state_dict(torch.load(args.policy))
    plans = {'policy': args.policy, 'maps': list(TEST_MAPS), 'marlas': [], 'simple': []}
    for seed in TEST_MAPS:
        plans['marlas'].append(run_episode(hot_map(seed), NetworkChooser(net))['paths'])
        plans['simple'].append(run_episode(hot_map(seed), SimpleRule())['paths'])
    with open(args.out, 'w') as f:
        json.dump(plans, f)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
