"""Train the MARLAS policy with REINFORCE (section 4.3).

    python -m marlas.train --out run_name

Centralised training, decentralised execution: every robot runs the same policy on its own
features. Each update collects M episodes on one training map with random starts; the
baseline at each step is the mean return over those M episodes for that robot.
Writes only to --out: log.csv, policy.pt, config.json, curve.png.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import torch

from marlas import ASSUMPTIONS, PAPER, check_out_dir
from marlas.beliefs import TeamKnowledge
from marlas.env import SamplingEnv
from marlas.field import gmm_field
from marlas.metrics import coverage, discounted_return, pairwise_overlap
from marlas.policy import Policy, rollout


def make_world(cfg, seed):
    field = gmm_field(cfg['size'], cfg['size'], rng=cfg['field_seed'])
    env = SamplingEnv(field, n_robots=cfg['robots'], horizon=cfg['horizon'], rng=seed)
    return env, TeamKnowledge(env, comm_radius=cfg['comm_radius'], rng=seed)


def collect(job):
    """Worker: run one episode with the given weights. Returns arrays + the paths."""
    cfg, weights, seed, sample = job
    torch.set_num_threads(1)
    policy = Policy()
    policy.load_state_dict(weights)
    env, team = make_world(cfg, seed)
    rng = np.random.default_rng(seed)
    out = rollout(env, team, lambda f: policy.act(f, rng, sample=sample), rng,
                  avoid=cfg['avoid'])
    return out + (env.paths, env.prior)


def returns(rewards, gamma):
    """(M, T, n) rewards -> discounted return from each step, same shape."""
    g = np.zeros_like(rewards)
    running = np.zeros(rewards[:, 0].shape)
    for t in range(rewards.shape[1] - 1, -1, -1):
        running = rewards[:, t] + gamma * running
        g[:, t] = running
    return g


def evaluate(pool, cfg, policy, seeds):
    weights = {k: v.clone() for k, v in policy.state_dict().items()}
    results = pool.map(collect, [(cfg, weights, s, False) for s in seeds])
    disc = [discounted_return(r, cfg['gamma']).mean() for _, _, _, r, _, _ in results]
    over = [pairwise_overlap(p) for *_, p, _ in results]
    cov = [coverage(prior, p, cfg['horizon']) for *_, p, prior in results]
    return float(np.mean(disc)), float(np.mean(over)), float(np.mean(cov)), results[-1][4]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--updates', type=int, default=300)
    ap.add_argument('--robots', type=int, default=PAPER['n_robots'])
    ap.add_argument('--size', type=int, default=PAPER['map_size'][0])
    ap.add_argument('--horizon', type=int, default=PAPER['horizon'])
    ap.add_argument('--batch', type=int, default=PAPER['batch_trajectories'])
    ap.add_argument('--lr', type=float, default=ASSUMPTIONS['learning_rate'])
    ap.add_argument('--field-seed', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--no-avoid', action='store_true', help='no repulsion / random-move overrides (training and evaluation)')
    ap.add_argument('--own-reward', action='store_true', help="train each robot on its own reward, not the team's mean")
    args = ap.parse_args()

    out = check_out_dir(args.out)
    cfg = {'robots': args.robots, 'size': args.size, 'horizon': args.horizon, 'field_seed': args.field_seed,
           'comm_radius': PAPER['comm_radius'], 'gamma': PAPER['gamma'],
           'avoid': ASSUMPTIONS['avoid_in_training'] and not args.no_avoid,
           'team_reward': ASSUMPTIONS['team_reward'] and not args.own_reward}
    (out / 'config.json').write_text(json.dumps({'cfg': cfg, 'args': vars(args), 'paper': PAPER,
                                                 'assumptions': ASSUMPTIONS}, indent=2, default=str))
    torch.manual_seed(args.seed)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    eval_seeds = [10_000 + k for k in range(args.eval_episodes)]  # same starts at every evaluation
    log_rows = []
    best = -np.inf
    print(f'{args.robots} robots, {args.size}x{args.size}, {args.horizon} steps, batch {args.batch}, '
          f'{args.updates} updates, {args.workers} workers -> {out}')

    with get_context('spawn').Pool(args.workers) as pool, open(out / 'log.csv', 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['update', 'seconds', 'train_disc_reward', 'eval_disc_reward', 'eval_overlap', 'eval_coverage'])
        start = time.time()
        for u in range(1, args.updates + 1):
            weights = {k: v.clone() for k, v in policy.state_dict().items()}
            seeds = [args.seed * 1_000_000 + u * args.batch + k for k in range(args.batch)]
            batch = pool.map(collect, [(cfg, weights, s, True) for s in seeds])
            feats = np.stack([b[0] for b in batch])     # (M, T, n, f)
            moves = np.stack([b[1] for b in batch])     # (M, T, n)
            mask = np.stack([b[2] for b in batch])      # (M, T, n)
            rewards = np.stack([b[3] for b in batch])   # (M, T, n)

            train_r = rewards.mean(axis=2, keepdims=True).repeat(rewards.shape[2], 2) if cfg['team_reward'] else rewards
            g = returns(train_r, cfg['gamma'])
            adv = g - g.mean(axis=0, keepdims=True)  # per-step, per-robot baseline over the M episodes
            adv = adv / (adv.std() + 1e-8)

            logits = policy(torch.as_tensor(feats, dtype=torch.float32))
            logp = torch.log_softmax(logits, dim=-1).gather(-1, torch.as_tensor(moves)[..., None]).squeeze(-1)
            m = torch.as_tensor(mask, dtype=torch.float32)
            loss = -(logp * torch.as_tensor(adv, dtype=torch.float32) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()

            train_disc = float(np.mean([discounted_return(r, cfg['gamma']).mean() for r in rewards]))
            row = [u, round(time.time() - start, 1), round(train_disc, 4), '', '', '']
            if u % args.eval_every == 0 or u == args.updates:
                disc, over, cov, _ = evaluate(pool, cfg, policy, eval_seeds)
                row[3:] = [round(disc, 4), round(over, 2), round(cov, 4)]
                torch.save(policy.state_dict(), out / 'policy_last.pt')
                if disc > best:
                    best = disc
                    torch.save(policy.state_dict(), out / 'policy.pt')
                print(f'update {u:4d}  {row[1]:7.0f} s  train {train_disc:6.3f}  eval {disc:6.3f}  '
                      f'overlap {over:5.1f}  coverage {cov:.3f}', flush=True)
            writer.writerow(row)
            fh.flush()
            log_rows.append(row)
    plot(out, log_rows)
    print(f'best eval discounted reward {best:.3f}; saved {out / "policy.pt"}')


def plot(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r[0] for r in rows], [r[2] for r in rows], lw=0.8, alpha=0.6, label='training (sampled moves)')
    ev = [r for r in rows if r[3] != '']
    ax.plot([r[0] for r in ev], [r[3] for r in ev], 'o-', ms=3, label='evaluation (best move)')
    ax.set_xlabel('update')
    ax.set_ylabel('discounted reward per robot')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / 'curve.png', dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    main()
