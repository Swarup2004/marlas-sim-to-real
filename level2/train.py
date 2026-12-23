"""Train the low-level policies with PPO.

    python -m level2.train --out runs/level2 --bc 40 --updates 600 --seed 4       # level 2, about 1 hour
    python -m level2.train --sim level3 --out runs/level3 --bc 40                 # level 3

Level 2 = tilt and thrust at 50 Hz (level2/sim.py). Level 3 = four motor forces at 100 Hz (level3/sim.py).
Both use this file, --sim picks the simulator.

The network is small (2 x 64) so that level 3 fits on the drone's own processor.
Crashed drones restart straight away. The checkpoint with the lowest (mean error in m + crash share)
on a fixed test is kept.
"""
import argparse
import csv
import importlib
import json
import time

import torch
import torch.nn as nn

from level2 import sim as SIM          # --sim level3 replaces this one, see use()
from marlas import check_out_dir


def use(name):
    """Switch to the simulator of 'level2' or 'level3'."""
    global SIM
    SIM = importlib.import_module(f'{name}.sim')
    return SIM


def teacher():
    """The hand-made controller that the warm start copies."""
    return SIM.PID(kiz=6.0) if SIM.__name__ == 'level2.sim' else SIM.PID()


class Net(nn.Module):
    def __init__(self, hidden=64, log_std=-1.0, obs_dim=None, act_dim=None):
        super().__init__()
        n_obs = obs_dim or SIM.OBS_DIM
        n_act = act_dim or getattr(SIM, 'ACT_DIM', 3)
        self.pi = nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(),
                                nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, n_act))
        self.v = nn.Sequential(nn.Linear(n_obs, 256), nn.Tanh(),
                               nn.Linear(256, 256), nn.Tanh(),
                               nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((n_act,), float(log_std)))

    def dist(self, o):
        return torch.distributions.Normal(torch.tanh(self.pi(o)), self.log_std.exp())

    def act(self, o):
        with torch.no_grad():
            return torch.tanh(self.pi(o))


# ---- testing ----

def fly(quad, controller, steps, before_step=None):
    """Fly all drones for a number of steps. before_step(s, quad) can set new goals.

    crash     share of drones that crashed
    rms       mean tracking error (m) of the drones that did not crash
    worst_p95 95% of the drones never got further away than this (m)
    """
    B = quad.B
    crashed = torch.zeros(B, dtype=torch.bool)
    err2, n, worst = torch.zeros(B), torch.zeros(B), torch.zeros(B)
    obs = quad.obs()
    for s in range(steps):
        if before_step is not None:
            before_step(s, quad)
        obs, _, crash, _ = quad.step(controller(obs))
        crashed |= crash
        flying = ~crashed
        err = (quad.p - quad.ref).norm(dim=-1)
        err2 += torch.where(flying, err ** 2, 0)
        n += flying.float()
        worst = torch.where(flying, torch.maximum(worst, err), worst)
    rms = (err2 / n.clamp(min=1)).sqrt()
    return dict(crash=float(crashed.float().mean()),
                rms=float(rms[~crashed].mean()) if (~crashed).any() else 9.0,
                worst_p95=float(worst.quantile(0.95)))


def new_goal_every_half_second(s, quad):
    if s % int(round(0.5 / SIM.CTRL_DT)) == 0:
        quad.random_goals(torch.ones(quad.B, dtype=torch.bool))


def evaluate(controller, B=2048, seed=123, randomise=True, horizon_s=10.0):
    quad = SIM.Quad(B, seed, randomise, horizon_s)
    quad.reset()
    return fly(quad, controller, quad.T, new_goal_every_half_second)


# ---- training ----

def restart(quad, ended):
    """Reset the drones that crashed or ran out of time."""
    idx = torch.nonzero(ended).flatten()
    quad.reset(idx)
    if len(idx):
        quad.t[idx] = 0
    return len(idx) > 0


def warm_start(net, quad, obs, a, goal_chance):
    """Copy the hand-made controller on the states it visits itself."""
    pid = teacher()
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    for _ in range(a.bc):
        X, Y = [], []
        for _ in range(a.steps):
            quad.random_goals(torch.rand(a.drones) < goal_chance)
            action = pid(obs)
            X.append(obs)
            Y.append(action)
            obs, _, crash, timeout = quad.step(action)
            restart(quad, crash | timeout)
        X, Y = torch.cat(X), torch.cat(Y)
        for idx in torch.randperm(len(X)).split(4096):
            loss = ((torch.tanh(net.pi(X[idx])) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print('after the warm start', evaluate(net.act), flush=True)
    return obs


def collect(net, quad, obs, a, goal_chance):
    """a.steps steps of all drones with exploration noise."""
    data = {k: [] for k in ('obs', 'act', 'logp', 'reward', 'value', 'ended', 'next_value')}
    for _ in range(a.steps):
        quad.random_goals(torch.rand(a.drones) < goal_chance)
        with torch.no_grad():
            d = net.dist(obs)
            action = d.sample()
            logp = d.log_prob(action).sum(-1)
            value = net.v(obs).squeeze(-1)
        next_obs, reward, crash, timeout = quad.step(action)
        with torch.no_grad():
            # a crash is really the end (value 0), a timeout is not: the flight could have gone on
            next_value = torch.where(crash, 0.0, net.v(next_obs).squeeze(-1))
        ended = crash | timeout
        for k, v in zip(data, (obs, action, logp, reward, value, ended.float(), next_value)):
            data[k].append(v)
        obs = quad.obs() if restart(quad, ended) else next_obs
    return data, obs


def advantages(data, a):
    """GAE"""
    adv = torch.zeros(a.steps, a.drones)
    g = torch.zeros(a.drones)
    for t in range(a.steps - 1, -1, -1):
        delta = data['reward'][t] + a.gamma * data['next_value'][t] - data['value'][t]
        g = delta + a.gamma * a.lam * (1 - data['ended'][t]) * g
        adv[t] = g
    returns = adv + torch.stack(data['value'])
    return adv.flatten(), returns.flatten()


def ppo_update(net, opt, data, a):
    adv, returns = advantages(data, a)
    obs, act, old_logp = (torch.cat(data[k]) for k in ('obs', 'act', 'logp'))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(a.epochs):
        for idx in torch.randperm(len(obs)).split(a.minibatch):
            ratio = (net.dist(obs[idx]).log_prob(act[idx]).sum(-1) - old_logp[idx]).exp()
            clipped = ratio.clamp(1 - a.clip, 1 + a.clip)
            policy_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
            value_loss = ((net.v(obs[idx]).squeeze(-1) - returns[idx]) ** 2).mean()
            opt.zero_grad()
            (policy_loss + 0.5 * value_loss).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()


def arguments():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--sim', default='level2', choices=['level2', 'level3'])
    ap.add_argument('--updates', type=int, default=600)
    ap.add_argument('--drones', type=int, default=1024)
    ap.add_argument('--steps', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatch', type=int, default=8192)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bc', type=int, default=0, help='warm start: batches of copying the hand-made controller')
    ap.add_argument('--init', default=None, help='continue from this policy.pt')
    ap.add_argument('--reset-std', type=float, default=None,
                    help='set the log std of the exploration noise again (after long training it gets too small to learn)')
    ap.add_argument('--ref-amax', type=float, nargs=2, default=None,
                    help='level 3: the moving target accelerates at most this much, m/s^2, e.g. 1 4')
    ap.add_argument('--rand', nargs='*', default=[], help='change a randomisation range, e.g. act_delay=0,2')
    ap.add_argument('--eval-every', type=int, default=20)
    return ap.parse_args()


def main():
    a = arguments()
    use(a.sim)
    if a.ref_amax:
        SIM.REF_AMAX = tuple(a.ref_amax)
    for item in a.rand:
        key, values = item.split('=')
        kind = int if key.endswith('delay') else float
        SIM.RAND[key] = tuple(kind(x) for x in values.split(','))

    out = check_out_dir(a.out)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    quad = SIM.Quad(a.drones, a.seed)
    quad.reset()
    quad.t = torch.randint(0, quad.T, (a.drones,))      # so the drones do not all time out together
    goal_chance = SIM.CTRL_DT / 0.5                     # a new goal every 0.5 s on average

    net = Net(log_std=-1.5 if a.bc else -1.0)
    if a.init:
        net.load_state_dict(torch.load(a.init))
    if a.reset_std is not None:
        with torch.no_grad():
            net.log_std.fill_(a.reset_std)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    with open(out / 'config.json', 'w') as f:
        json.dump(dict(args=vars(a), randomisation=SIM.RAND), f, indent=1)

    obs = quad.obs()
    start = time.time()
    best = float('inf')
    if a.bc:
        obs = warm_start(net, quad, obs, a, goal_chance)

    with open(out / 'log.csv', 'w', newline='', buffering=1) as f:
        log = csv.writer(f)
        log.writerow(['update', 'seconds', 'crash', 'rms', 'worst_p95', 'std'])
        for u in range(1, a.updates + 1):
            data, obs = collect(net, quad, obs, a, goal_chance)
            ppo_update(net, opt, data, a)
            if u % a.eval_every == 0 or u == a.updates:
                r = evaluate(net.act)
                std = float(net.log_std.detach().exp().mean())
                log.writerow([u, round(time.time() - start), round(r['crash'], 4), round(r['rms'], 4),
                              round(r['worst_p95'], 3), round(std, 3)])
                if r['rms'] + r['crash'] < best:
                    best = r['rms'] + r['crash']
                    torch.save(net.state_dict(), out / 'policy.pt')
                print(f"{u:5d} {time.time() - start:6.0f}s  crash {100 * r['crash']:.1f}%  "
                      f"error {100 * r['rms']:.1f} cm  best {best:.3f}", flush=True)
    torch.save(net.state_dict(), out / 'policy_last.pt')


if __name__ == '__main__':
    main()
