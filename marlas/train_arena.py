"""Train the 5 x 5 policy that flew on the real drones (REINFORCE, new map every episode).

    python -m marlas.train_arena --out runs/grid                 # 4 settings, 5 to 15 minutes
    python -m marlas.train_arena --out runs/grid --updates 100   # quick test

Each update:
  1. play 40 episodes on 40 new maps, sampling the moves
  2. return at every step = team reward now + gamma * return at the next step
  3. advantage = return - mean return of the 40 episodes at that step
  4. push up the probability of moves with a positive advantage
The maps are numbered. The policy that flew used maps 0 to 119,999, which by mistake includes the validation
maps and the first 200 test maps (each once). For a clean new training use --first-map 1000000.
Every 100 updates the policy is tested on the 60 validation maps and the best one is saved.
"""
import argparse
import json
import time
from multiprocessing import get_context

import numpy as np
import torch

from marlas import check_out_dir
from marlas.arena import N_DRONES, VAL_MAPS, NetworkChooser, mean_value, run_episode
from marlas.field import hot_map
from marlas.policy import Policy

EPISODES = 40
MOVES_PER_RUN = 5


def train(job):
    gamma, lr, entropy, seed, updates, first_map, out = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Policy()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    name = f'g{gamma}_l{lr}_e{entropy}_s{seed}'
    best, best_update = -1.0, 0
    map_seed = first_map + seed * 10 ** 7
    start = time.time()

    for u in range(1, updates + 1):
        batch = []
        for _ in range(EPISODES):
            batch.append(run_episode(hot_map(map_seed), NetworkChooser(net, sample=True), MOVES_PER_RUN,
                                     seed=map_seed, record=True))
            map_seed += 1
        x = torch.as_tensor(np.stack([b['features'] for b in batch]), dtype=torch.float32)
        actions = torch.as_tensor(np.stack([b['actions'] for b in batch]))
        masks = torch.as_tensor(np.stack([b['masks'] for b in batch]))
        valid = np.stack([b['valid'] for b in batch])[..., None].repeat(N_DRONES, 2)

        # team reward: every drone gets the mean reward of the three
        rewards = np.stack([b['rewards'] for b in batch]).mean(2, keepdims=True).repeat(N_DRONES, 2)
        returns = np.zeros_like(rewards)
        running = np.zeros(rewards[:, 0].shape)
        for t in range(MOVES_PER_RUN - 1, -1, -1):
            running = rewards[:, t] + gamma * running
            returns[:, t] = running
        adv = (returns - returns.mean(0, keepdims=True)) * valid
        adv = adv / (adv[valid > 0].std() + 1e-8)
        adv = torch.as_tensor(adv, dtype=torch.float32)

        logp = torch.log_softmax(net(x).masked_fill(~masks, -1e9), -1)
        chosen = logp.gather(-1, actions[..., None]).squeeze(-1)
        spread = -(logp.exp() * logp.where(masks, torch.zeros(1))).sum(-1)     # entropy
        loss = -(chosen * adv).mean() - entropy * spread.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()

        if u % 100 == 0 or u == updates:
            value = mean_value(NetworkChooser(net), VAL_MAPS, MOVES_PER_RUN)
            print(f'{name}  update {u:4d}  validation {100 * value:.1f}%  {time.time() - start:.0f} s', flush=True)
            if value > best:
                best, best_update = value, u
                torch.save(net.state_dict(), f'{out}/policy_{name}.pt')
    return {'name': name, 'val': best, 'update': best_update, 'sec': round(time.time() - start)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='runs/grid')
    ap.add_argument('--updates', type=int, default=3000)
    ap.add_argument('--first-map', type=int, default=0, help='0 repeats the training of the policy that flew')
    args = ap.parse_args()
    out = check_out_dir(args.out)

    jobs = [(gamma, 1e-3, entropy, 0, args.updates, args.first_map, str(out)) for gamma in (0.9, 0.99) for entropy in (0.0, 0.01)]
    with get_context('spawn').Pool(4) as pool:
        results = pool.map(train, jobs)
    best = max(results, key=lambda r: r['val'])
    (out / 'train.json').write_text(json.dumps(results, indent=1))

    # keep the best one under a fixed name, also as plain numpy weights for the flight script
    weights = torch.load(out / f"policy_{best['name']}.pt")
    torch.save(weights, out / 'policy.pt')
    export_npz(weights, out / 'policy.npz')
    print(f"best: {best['name']}, validation {100 * best['val']:.1f}% at update {best['update']}")
    print(f'saved {out}/policy.pt and policy.npz')


def export_npz(weights, path):
    layers = [k[:-len('.weight')] for k in weights if k.endswith('.weight')]
    arrays = {}
    for i, layer in enumerate(layers):
        arrays[f'w{i}'] = weights[layer + '.weight'].numpy()
        arrays[f'b{i}'] = weights[layer + '.bias'].numpy()
    np.savez(path, **arrays)


if __name__ == '__main__':
    main()
