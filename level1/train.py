"""Train the level 1 policy with PPO. One network is shared by the 3 drones.

    python -m level1.train --out runs/run6 --target --updates 4000 --seed 6              # run 6
    python -m level1.train --out runs/run7 --target --updates 4000 --seed 7 --bc 150     # run 7

About an hour each on a laptop CPU. The only differences between the two are the seed and --bc 150:
run 7 first copies a simple hand-made rule for 150 batches (warm start), then trains with the same
PPO, the same reward and the same 0.35 m gap penalty as run 6.

Every episode has a new random map and new random drone behaviour (world.RAND). All drones are
trained on the team reward. Validation maps 10000-10059 pick the checkpoint. The test maps
(20000-20199) are only used in level1.evaluate.
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn

from level1.baselines import Greedy
from level1.world import N, P, RAND, World, hot_map
from marlas import check_out_dir

VAL = range(10_000, 10_060)


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class ActorCritic(nn.Module):
    """pi: the policy (flies). v: the value estimate (only used in training)."""

    def __init__(self, obs_dim, hidden=128, log_std=-0.5):
        super().__init__()
        self.pi = mlp(obs_dim, 2, hidden)
        self.v = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((2,), float(log_std)))

    def value(self, o):
        return self.v(o).squeeze(-1)

    def dist(self, o):
        return torch.distributions.Normal(torch.tanh(self.pi(o)), self.log_std.exp())

    def act(self, o):
        """The mean action, without exploration noise. Used for testing and flying."""
        with torch.no_grad():
            return torch.tanh(self.pi(torch.as_tensor(o))).numpy()


def load(folder):
    """Load a trained run (config.json and policy.pt)."""
    with open(f'{folder}/config.json') as f:
        target = json.load(f)['target']
    net = ActorCritic(World(1).obs_dim)
    net.load_state_dict(torch.load(f'{folder}/policy.pt'))
    net.eval()
    return net, target


def evaluate(net, maps, seed=0, randomise=True, target=False):
    world = World(len(maps), seed, randomise, target=target)
    obs = world.reset([hot_map(s) for s in maps])
    done = False
    while not done:
        obs, _, done = world.step(net.act(obs))
    return world.score(), world.min_sep


def warm_start(net, world, batches, map_seed):
    """Copy the hand-made rule (baselines.Greedy) before the RL starts.

    The rule only heads for the best cells. With target points it has no rule for keeping apart,
    so after this step the drones still pass too close on every validation map. PPO has to fix that.
    """
    teacher = Greedy()
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    for k in range(batches):
        obs = world.reset([hot_map(map_seed + j) for j in range(world.B)])
        map_seed += world.B
        done = False
        X, Y = [], []
        while not done:
            action = np.clip(teacher(world), -1, 1)
            X.append(obs)
            Y.append(action)
            obs, _, done = world.step(action)
        X = torch.as_tensor(np.concatenate(X)).reshape(-1, world.obs_dim)
        Y = torch.as_tensor(np.concatenate(Y), dtype=torch.float32).reshape(-1, 2)
        for idx in torch.randperm(len(X)).split(2048):
            loss = ((torch.tanh(net.pi(X[idx])) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (k + 1) % 10 == 0:
            print(f'warm start {k + 1}/{batches}: imitation loss {loss.item():.4f}, '
                  f'score of the hand-made rule {world.score().mean():.3f}', flush=True)
    score, sep = evaluate(net, VAL, seed=1, target=world.target)
    print(f'after the warm start: validation {score.mean():.3f}, '
          f'maps with a close pass {(sep < P["min_gap"]).mean():.2f}', flush=True)
    return map_seed


def collect(net, world, map_seed):
    """Fly one batch of episodes with exploration. Returns lists with one entry per decision."""
    obs = world.reset([hot_map(map_seed + k) for k in range(world.B)])
    O, A, LP, R, V = [], [], [], [], []
    done = False
    while not done:
        o = torch.as_tensor(obs)
        with torch.no_grad():
            d = net.dist(o)
            action = d.sample()
            logp = d.log_prob(action).sum(-1)
            value = net.value(o)
        obs, r, done = world.step(action.numpy())
        team = r.sum(1, keepdims=True).repeat(N, 1)       # every drone gets the reward of the whole team
        O.append(o)
        A.append(action)
        LP.append(logp)
        V.append(value)
        R.append(torch.as_tensor(team, dtype=torch.float32))
    return O, A, LP, R, V


def advantages(R, V, gamma, lam):
    """GAE. The episode really ends after the last decision, so nothing is added after it."""
    T = len(R)
    adv = torch.zeros(T, *R[0].shape)
    g = torch.zeros(R[0].shape)
    for t in range(T - 1, -1, -1):
        next_value = V[t + 1] if t + 1 < T else torch.zeros_like(V[t])
        g = R[t] + gamma * next_value - V[t] + gamma * lam * g
        adv[t] = g
    return adv, adv + torch.stack(V)


def ppo_update(net, opt, batch, a):
    O, A, LP, adv, ret = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(a.epochs):
        for idx in torch.randperm(len(O)).split(max(1, a.minibatch // N)):
            ratio = (net.dist(O[idx]).log_prob(A[idx]).sum(-1) - LP[idx]).exp()
            clipped = ratio.clamp(1 - a.clip, 1 + a.clip)
            policy_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
            value_loss = ((net.value(O[idx]) - ret[idx]) ** 2).mean()
            opt.zero_grad()
            (policy_loss + 0.5 * value_loss).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--updates', type=int, default=4000)
    ap.add_argument('--worlds', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatch', type=int, default=4096)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=None, help='continue from this policy.pt')
    ap.add_argument('--target', action='store_true', help='actions are target points, not velocities')
    ap.add_argument('--bc', type=int, default=0, help='warm start: batches of copying the hand-made rule')
    ap.add_argument('--eval-every', type=int, default=20)
    a = ap.parse_args()

    out = check_out_dir(a.out)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    world = World(a.worlds, a.seed, target=a.target)
    net = ActorCritic(world.obs_dim, log_std=-1.0 if a.bc else -0.5)
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    with open(out / 'config.json', 'w') as f:
        json.dump(dict(args=vars(a), world=P, randomisation=RAND, target=a.target), f, indent=1)

    start = time.time()
    best = -1.0
    map_seed = 1_000_000 + a.seed * 10_000_000
    if a.bc:
        map_seed = warm_start(net, world, a.bc, map_seed)

    with open(out / 'log.csv', 'w', newline='', buffering=1) as f:
        log = csv.writer(f)
        log.writerow(['update', 'seconds', 'train_score', 'val_score', 'val_min_sep', 'close_pass_share', 'std'])
        for u in range(1, a.updates + 1):
            O, A, LP, R, V = collect(net, world, map_seed)
            map_seed += a.worlds
            adv, ret = advantages(R, V, a.gamma, a.lam)
            batch = [x.reshape(-1, *x.shape[2:]) for x in (torch.stack(O), torch.stack(A), torch.stack(LP), adv, ret)]
            ppo_update(net, opt, batch, a)

            if u % a.eval_every == 0 or u == a.updates:
                score, sep = evaluate(net, VAL, seed=1, target=a.target)
                val = float(score.mean())
                close = float((sep < P['min_gap']).mean())
                train_score = float(world.score().mean())
                std = float(net.log_std.detach().exp().mean())
                log.writerow([u, round(time.time() - start, 1), round(train_score, 4), round(val, 4),
                              round(float(sep.min()), 3), round(close, 3), round(std, 3)])
                # save the best score, but only if at most 5% of the maps had a pass under 0.35 m
                if close <= 0.05 and val > best:
                    best = val
                    torch.save(net.state_dict(), out / 'policy.pt')
                print(f'{u:5d} {time.time() - start:6.0f}s  train {train_score:.3f}  val {val:.3f}  '
                      f'close {close:.2f}  closest {sep.min():.2f} m  best {best:.3f}', flush=True)
    torch.save(net.state_dict(), out / 'policy_last.pt')


if __name__ == '__main__':
    main()
