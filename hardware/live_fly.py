"""Live MARLAS on the real drones (sim to real): the policy picks every next cell during the flight.

    python hardware/live_fly.py --field-plan plans/live_mapB_simple_rule.json --moves 5 --dry-run
    python hardware/live_fly.py --field-plan plans/live_mapB_simple_rule.json --moves 5

At each step it reads where the three drones really are, rounds that to the grid, and lets the
policy choose from there with the same safety rule as in training (no shared cell, no pass within
0.45 m). The value map is still simulated: there is no real sensor. If a drone drifted into another
cell, the planner continues from the real cell. All safety stops of team_fly.py apply.
Saves flights/<stamp>_live_plan.json (field, chosen paths, every decision) for team_report.py.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so marlas/ and level1..3/ are found

MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]   # same order as marlas.env
MIN_GAP = 0.45   # m, as in training


def gap(a, b, c, d, cell):
    """Closest distance (m) of two same-time straight moves a->b and c->d, in cells."""
    px, py = a[0] - c[0], a[1] - c[1]
    qx, qy = (b[0] - a[0]) - (d[0] - c[0]), (b[1] - a[1]) - (d[1] - c[1])
    qq = qx * qx + qy * qy
    s = 0.0 if qq == 0 else max(0.0, min(1.0, -(px * qx + py * qy) / qq))
    return math.hypot(px + qx * s, py + qy * s) * cell


class LivePlanner:
    def __init__(self, field, net, start_cells, moves, cell, order=(0, 1, 2)):
        from marlas import PAPER
        from marlas.beliefs import TeamKnowledge
        from marlas.env import SamplingEnv
        self.F = np.asarray(field, float)
        self.n = self.F.shape[0]
        self.cell = cell
        self.o = (self.n - 1) / 2
        self.net, self.order, self.moves = net, order, moves
        self.env = SamplingEnv(self.F, n_robots=3, horizon=moves, rng=0)
        reset = self.env.reset
        self.env.reset = lambda x=None: reset([list(c) for c in start_cells])
        self.env.reset()
        self.team = TeamKnowledge(self.env, comm_radius=PAPER['comm_radius'] * self.n / 30, rng=0)
        self.team.reset()
        self.log = []
        self.paths = [[list(map(int, c))] for c in start_cells]

    def xy(self, c):
        return ((c[0] - self.o) * self.cell, (c[1] - self.o) * self.cell)

    def cell_of(self, p):
        return tuple(int(min(self.n - 1, max(0, round(v / self.cell + self.o)))) for v in p[:2])

    def safe(self, i, pos, nxt, q):
        for j in range(3):
            if j == i:
                continue
            if j in nxt:
                if gap(pos[i], q, pos[j], nxt[j], self.cell) < MIN_GAP:
                    return False
            elif math.dist(q, pos[j]) * self.cell < MIN_GAP:
                return False
        return True

    def next(self, real_xy):
        """real_xy: where each drone is now. Returns the next goal (x, y) per drone."""
        from marlas.features import robot_features
        real = [self.cell_of(p) for p in real_xy]
        planned = [tuple(int(v) for v in p) for p in self.env.pos]
        drift = [i for i in range(3) if real[i] != planned[i]]
        for i in drift:
            self.env.pos[i] = real[i]          # continue from where the drone really is
        f = np.stack([robot_features(self.team, i) for i in range(3)])
        L = self.net(f)
        pos = {i: real[i] for i in range(3)}
        # the drones choose one after another; if someone gets boxed in, try another order
        first = tuple(self.order)
        for order in [first] + [o for o in itertools.permutations(range(3)) if o != first]:
            nxt = {}
            act = [None] * 3
            for i in order:
                ok = []
                for m, (dr, dc) in enumerate(MOVES):
                    q = (pos[i][0] + dr, pos[i][1] + dc)
                    if 0 <= q[0] < self.n and 0 <= q[1] < self.n and self.safe(i, pos, nxt, q):
                        ok.append(m)
                if not ok:
                    break
                act[i] = max(ok, key=lambda m: L[i][m])
                nxt[i] = (pos[i][0] + MOVES[act[i]][0], pos[i][1] + MOVES[act[i]][1])
            if len(nxt) == 3:
                break
        boxed = any(a is None for a in act)
        if boxed:   # someone has no safe move: everyone holds this step
            goals = [self.xy(real[i]) for i in range(3)]
        else:
            self.env.step(np.array(act))
            self.team.update()
            goals = [self.xy(nxt[i]) for i in range(3)]
        for i in range(3):
            self.paths[i].append(list(nxt[i]) if not boxed else list(real[i]))
        self.log.append({'t': round(time.time(), 2), 'real_cells': [list(c) for c in real], 'drift': drift,
                         'boxed_in': boxed, 'moves': act, 'next_cells': [p[-1] for p in self.paths]})
        return goals


def live_team(planner, *args):
    import team_fly as tf

    class LiveTeam(tf.Team):
        def n_steps(self):
            return planner.moves + 1
        def goals(self, k):
            if k == 0:
                return [planner.xy(c[0]) for c in planner.paths]
            return planner.next([d.latest or d.start for d in self.drones])
    return LiveTeam(*args)


class NumpyPolicy:
    """The MARLAS network (two tanh layers, 8 outputs) run with numpy, so the flight environment needs no torch."""

    def __init__(self, path):
        w = np.load(path)
        self.layers = [(w[f'w{i}'], w[f'b{i}']) for i in range(len(w.files) // 2)]

    def __call__(self, f):
        x = np.asarray(f, float)
        for k, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if k < len(self.layers) - 1:
                x = np.tanh(x)
        return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--policy', default='policies/grid_flown/policy.npz')
    ap.add_argument('--field-plan', required=True, help='a plan file whose map (field) to use')
    ap.add_argument('--moves', type=int, default=8)
    ap.add_argument('--height', type=float, default=1.0)
    ap.add_argument('--assign', nargs=3, default=['cf1', 'cf2', 'cf3'])
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    fp = json.load(open(a.field_plan))
    g = fp['grid']
    starts = [p[0] for p in fp['paths']]
    planner = LivePlanner(fp['field'], NumpyPolicy(a.policy), starts, a.moves, g['cell_m'])
    stamp = time.strftime('%Y-%m-%d_%H%M%S')
    out = os.path.abspath(f'flights/{stamp}_live_plan.json')
    os.makedirs('flights', exist_ok=True)
    plan = {'grid': g, 'field': fp['field'], 'paths': [[c] * (a.moves + 1) for c in starts],
            'method': 'MARLAS live', 'map': fp.get('map', ''), 'policy': a.policy, 'moves': a.moves}

    def save():
        plan['paths'] = planner.paths
        plan['decisions'] = planner.log
        json.dump(plan, open(out, 'w'), indent=1)
    if a.dry_run:   # decide every step as if each drone reached its goal exactly
        here = [planner.xy(c) for c in starts]
        for k in range(a.moves):
            here = planner.next(here)
        vis = {tuple(c) for p in planner.paths for c in p}
        F = np.asarray(fp['field'])
        value = 100 * sum(F[c] for c in vis) / F.sum()
        boxed = sum(d['boxed_in'] for d in planner.log)
        print(f'dry run: {len(vis)} of {F.size} cells, value {value:.1f}%, boxed-in steps {boxed}')
        for i, p in enumerate(planner.paths):
            print(f'  {a.assign[i]}: {p}')
        return
    import cflib.crtp
    import drones as lab
    import team_fly as tf
    from flight_log import FlightLog
    from swarm_check import close_all, connect_all
    from swarm_fly import parallel
    cflib.crtp.init_drivers()
    links, _ = connect_all({n: lab.URIS[n] for n in a.assign})
    try:
        if len(links) < 3:
            sys.exit(f'ABORT: no answer from {[n for n in a.assign if n not in links]}. Nothing flew.')
        team = [tf.TeamDrone(n, k, [planner.xy(starts[k])], links[n]) for k, n in enumerate(a.assign)]
        reasons = parallel(lambda d: d.preflight(), team)
        for d in team:
            state = f'NOT READY - {reasons[d]}' if reasons[d] else f'READY at ({d.start[0]:+.2f}, {d.start[1]:+.2f})'
            print(f'  {d.name}: {state}')
        if any(reasons.values()):
            sys.exit('\nABORT: every drone must be ready. Nothing flew.')
        if input(f'\nFly LIVE MARLAS with {a.assign}? Type yes: ').strip().lower() != 'yes':
            sys.exit('Not flying.')
        t = live_team(planner, team, plan, a.height)
        t.plan_path = out
        try:
            t.fly(FlightLog)
        finally:
            save()
            print(f'decisions saved to {out}')
    finally:
        close_all(links)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        if type(e).__name__ == 'Abort':
            sys.exit(1)
        raise
