"""Level 1 sim to real: the learned policy picks a velocity for each drone every 0.5 s, live.

    python hardware/level1_fly.py --policy policies/level1_run7/policy.npz --map A --dry-run     # simulated drones, no radio
    python hardware/level1_fly.py --policy policies/level1_run7/policy.npz --map A --assign cf2 cf3 cf4

Like live_fly.py, but no grid squares: every DECIDE_S the policy reads where the drones really are
(and the value map, still simulated: no real sensor) and returns a velocity for each. The laptop
sends those as world-frame velocity setpoints at 10 Hz; height is held by a small correction.
Starts (-1, 0), (0, 0), (+1, 0), nose along +y. All of team_fly.py's preflight checks and in-flight
safety stops apply (fence, jumps, height drop, link loss, 20 cm separation), plus a separation
shield: if two drones are within 0.40 m, the part of each velocity that closes the gap is removed.
Ctrl+C -> all land. Ctrl+C again -> all motors cut.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so marlas/ and level1..3/ are found

import demo_common as dc
from level1.shield import shield
from level1.world import HALF, target_velocity
import team_fly as tf

DECIDE_S = 0.5      # s between policy decisions (as in training)
SEND_HZ = 10        # velocity setpoints per second (the firmware drops a stale setpoint after 0.5 s)
VMAX = 0.3          # m/s, as in training
KZ = 1.0            # 1/s, height hold: vz = KZ * (target - z)
VZ_MAX = 0.2        # m/s
STARTS = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
MAPS = {'A': 20000, 'B': 20001, 'C': 20002}


class NumpyPolicy:
    """The actor's mean action with numpy only, so the flight env needs no torch. Weights from export_npz."""

    def __init__(self, path):
        z = np.load(path)
        self.W = [(z[f'w{i}'], z[f'b{i}']) for i in range(3)]
        self.target = bool(z['target']) if 'target' in z else False   # actions are target points, not velocities

    def act(self, o):
        h = np.asarray(o, np.float64)
        for i, (w, b) in enumerate(self.W):
            h = h @ w.T + b
            h = np.tanh(h)        # tanh after both hidden layers and on the output (as ActorCritic.act)
        return h


def load_policy(path):
    if path.endswith('.pt'):
        npz = path[:-3] + '.npz'
        if not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(path):
            sys.exit(f'Export the weights first (needs torch): python -m level1.export {path}')
        path = npz
    return NumpyPolicy(path)


class Brain:
    """Keeps the simulated value map up to date from real positions and asks the policy for velocities."""

    def __init__(self, net, field, horizon_s):
        from level1.world import World
        self.net = net
        self.w = World(1, 0, randomise=False, p=dict(horizon_s=horizon_s), target=net.target)
        self.goal = None
        self.w.reset([field])
        self.log = []

    def see(self, pos):
        """Called often with real (3, 2) positions: collect the squares the drones are in."""
        self.w.pos = np.asarray(pos, float)[None].copy()
        got = self.w._collect()
        self.w.collected += got.sum(1)

    def decide(self, pos, vel, t_index):
        w = self.w
        w.pos = np.asarray(pos, float)[None].copy()
        w.vel = np.asarray(vel, float)[None].copy()
        w.hist = [w.pos.copy()] * len(w.hist)
        w.t = t_index
        a = self.net.act(w.obs())[0]
        if self.net.target:
            self.goal = np.clip(a, -1, 1) * HALF
        else:
            v = np.clip(a, -1, 1) * VMAX
            sp = np.linalg.norm(v, axis=1, keepdims=True)
            self.v = v * np.minimum(1, VMAX / np.maximum(sp, 1e-9))
        v = self.velocity(pos)
        self.log.append(dict(t=t_index, pos=np.round(pos, 3).tolist(), vel=np.round(v, 3).tolist(),
                             goal=None if self.goal is None else np.round(self.goal, 3).tolist(), score=float(self.score())))
        return v

    def velocity(self, pos):
        """Current command: toward the goal (target policies, recomputed at every send) or the chosen velocity; shielded."""
        pos = np.asarray(pos, float)
        v = target_velocity(pos, self.goal, VMAX) if self.net.target else self.v
        return shield(pos, v)

    def score(self):
        return float(self.w.score()[0])


class Level1Team(tf.Team):
    def __init__(self, drones, height, brain, horizon_s):
        plan = dict(grid=dict(rows=5, cols=5, cell_m=0.5), paths=[[c] for c in [[0, 2], [2, 2], [4, 2]][:len(drones)]])
        super().__init__(drones, plan, height)
        self.brain, self.horizon_s = brain, horizon_s

    def land_all(self):
        self.in_air = False
        for d in self.drones:
            d.cf.commander.send_notify_setpoint_stop()   # hand control back to the high-level commander
        for d in self.drones:
            d.hl.land(d.start[2], self.land_s, yaw=dc.NOSE_YAW_RAD)

    def fly(self, flog_cls):
        for d in self.drones:
            self.attach(d, flog_cls)
            d.flog.start()
            if dc.has_param(d.cf, 'commander.enHighLevel'):
                d.cf.param.set_value('commander.enHighLevel', '1')
            d.cf.supervisor.send_arming_request(True)
        import threading
        threading.Thread(target=self.monitor, daemon=True).start()
        time.sleep(1.0)
        try:
            self.wait(0)
            print(f'-> all take off to {self.height:.2f} m')
            for d in self.drones:
                x, y, z0 = d.start
                d.flog.mark('takeoff', (x, y, z0 + self.height))
                d.hl.takeoff(z0 + self.height, self.up_s, yaw=dc.NOSE_YAW_RAD)
            self.wait(self.up_s + 0.5)
            self.in_air = True
            n_dec = int(round(self.horizon_s / DECIDE_S))
            per = int(round(DECIDE_S * SEND_HZ))
            prev = np.array([d.latest[:2] for d in self.drones])
            t_prev = time.time()
            vel = np.zeros_like(prev)
            for d in self.drones:
                d.flog.mark('level1 start', d.latest)
            for k in range(n_dec):
                pos = np.array([d.latest[:2] for d in self.drones])
                cmd = self.brain.decide(pos, vel, k)
                speeds = '  '.join(f'{d.name} v=({v[0]:+.2f},{v[1]:+.2f})' for d, v in zip(self.drones, cmd))
                print(f'-> {k * DECIDE_S:4.1f}s  {speeds}   collected {100 * self.brain.score():.0f}%')
                for _ in range(per):
                    pos = np.array([d.latest[:2] for d in self.drones])
                    now = time.time()
                    self.brain.see(pos)
                    vel = 0.7 * vel + 0.3 * (pos - prev) / max(now - t_prev, 1e-3)
                    prev, t_prev = pos, now
                    cmd = self.brain.velocity(pos)
                    for d, v in zip(self.drones, cmd):
                        vz = float(np.clip(KZ * (d.start[2] + self.height - d.latest[2]), -VZ_MAX, VZ_MAX))
                        d.cf.commander.send_velocity_world_setpoint(float(v[0]), float(v[1]), vz, 0.0)
                    self.wait(1.0 / SEND_HZ)
            print(f'-> done, collected {100 * self.brain.score():.1f}% of the map value. All land where they are')
            for d in self.drones:
                d.flog.mark('land', (d.latest[0], d.latest[1], d.start[2]))
            self.land_all()
            self.wait_landing()
        except BaseException as e:
            print(f'\n!! {type(e).__name__}: {e} -> ALL landing now  (Ctrl+C AGAIN = cut all motors)')
            try:
                self.land_all()
                self.wait_landing()
            except KeyboardInterrupt:
                for d in self.drones:
                    d.cf.supervisor.send_emergency_stop()
                print('!! EMERGENCY STOP: all motors cut')
            raise
        finally:
            self.stop_monitor.set()
            for d in self.drones:
                d.hl.stop()
                d.cf.supervisor.send_arming_request(False)
            time.sleep(0.3)
            for d in self.drones:
                d.flog.stop()
                if d.latest:
                    saved = d.flog.save(f'flight_{d.name}')[0]
                    print(f'{d.name}: last position ({d.latest[0]:+.2f}, {d.latest[1]:+.2f}) -> {saved}')


def dry_run(net, field, horizon_s, seed):
    """Same loop against the randomised simulator instead of the radio."""
    from level1.world import World
    w = World(1, seed, randomise=True, p=dict(horizon_s=horizon_s))
    w.reset([field])
    brain = Brain(net, field, horizon_s)
    vel = np.zeros((3, 2))
    per = int(round(DECIDE_S / w.p['dt']))
    for k in range(int(round(horizon_s / DECIDE_S))):
        pos = w.pos[0].copy()
        brain.decide(pos, w.vel[0], k)
        for _ in range(per):        # like the 10 Hz loop: re-aim and shield every sim step
            w.target = False
            w.sub = 1
            w.step((brain.velocity(w.pos[0]) / VMAX)[None])
            w.t -= 1
            brain.see(w.pos[0])
        w.t += 1
        where = '  '.join(f'({p[0]:+.2f},{p[1]:+.2f})' for p in w.pos[0])
        print(f'  {k * DECIDE_S:4.1f}s  {where}   {100 * brain.score():.0f}%')
    print(f'simulated: collected {100 * brain.score():.1f}%, closest pair {w.min_sep[0]:.2f} m')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--policy', default='policies/level1_run7/policy.npz')
    ap.add_argument('--map', default='A', choices=list(MAPS))
    ap.add_argument('--assign', nargs=3, default=['cf2', 'cf3', 'cf4'], help='drones at (-1,0), (0,0), (+1,0)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--seconds', type=float, default=15.0)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    from level1.world import hot_map
    field = hot_map(MAPS[a.map])
    net = load_policy(a.policy)
    if not 0.2 <= a.height <= 1.2:
        sys.exit('Keep --height between 0.2 and 1.2 m.')
    print(f'Map {a.map} (seed {MAPS[a.map]}), {a.seconds:.0f} s of live decisions every {DECIDE_S} s, '
          f'max {VMAX} m/s, at {a.height:.2f} m')
    if a.dry_run:
        return dry_run(net, field, a.seconds, a.seed)

    import cflib.crtp
    import drones as lab
    from flight_log import FlightLog
    from swarm_check import close_all, connect_all
    from swarm_fly import parallel
    cflib.crtp.init_drivers()
    print(f'Connecting to {a.assign}...')
    links, _ = connect_all({n: lab.URIS[n] for n in a.assign})
    try:
        missing = [n for n in a.assign if n not in links]
        if missing:
            sys.exit(f'ABORT: no answer from {missing}. Nothing flew.')
        team = [tf.TeamDrone(n, k, [STARTS[k]], links[n]) for k, n in enumerate(a.assign)]
        reasons = parallel(lambda d: d.preflight(), team)
        for d in team:
            state = f'NOT READY - {reasons[d]}' if reasons[d] else f'READY at ({d.start[0]:+.2f}, {d.start[1]:+.2f})'
            print(f'  {d.name}: {state}')
        if any(reasons.values()):
            sys.exit('\nABORT: every drone must be ready. Nothing flew.')
        if input(f'\nFly {a.assign} with live level 1 decisions? Type yes: ').strip().lower() != 'yes':
            sys.exit('Not flying.')
        brain = Brain(net, field, a.seconds)
        t = Level1Team(team, a.height, brain, a.seconds)
        t.plan_path = f'level1 {a.policy} map {a.map}'
        try:
            t.fly(FlightLog)
        finally:
            stamp = time.strftime('%Y-%m-%d_%H%M%S')
            os.makedirs('flights', exist_ok=True)
            with open(f'flights/{stamp}_level1.json', 'w') as f:
                json.dump(dict(policy=a.policy, map=a.map, seed=MAPS[a.map], field=field.tolist(), drones=a.assign,
                               height=a.height, decisions=brain.log, score=brain.score()), f)
            print(f'saved flights/{stamp}_level1.json, collected {100 * brain.score():.1f}%')
    finally:
        close_all(links)


if __name__ == '__main__':
    try:
        main()
    except (tf.Abort, KeyboardInterrupt):
        sys.exit(1)
