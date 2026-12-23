"""Fly a MARLAS plan with several drones at the same time, over one Crazyradio.

    python hardware/team_fly.py plans/live_mapA_simple_rule.json --dry-run
    python hardware/team_fly.py plans/live_mapA_simple_rule.json --assign cf1 cf2 cf3
    python hardware/team_fly.py plans/live_mapA_simple_rule.json --assign cf1 - cf3     # leave robot 1's path out

--assign gives the drone for each robot in the plan, in order. Axes: x to the right, y forward,
nose along +y on every first cell. Every drone starts each move together and takes the same time.

Nothing takes off unless every drone passes its checks. After takeoff, ALL drones land if any one:
  - leaves the grid (or the 3 x 3 x 3 m cube around the centre)
  - jumps, or drops more than 20 cm below its target height
  - stops sending its position for 0.8 s
  - comes within 20 cm of another drone
Ctrl+C -> all land. Ctrl+C again -> all motors cut. Each flight is saved by flight_log.py.
"""
import argparse
import itertools
import json
import math
import os
import sys
import threading
import time

import numpy as np

import demo_common as dc

SPEED = 0.25           # m/s between cells
MIN_MOVE_S = 1.0       # shortest time for one move
CLIMB_SPEED = 0.3      # m/s
TOUCH_Z = 0.04         # m above the start height: cut that drone's motors on landing
DESCENT_SPEED = 0.2    # m/s; faster landings hit the floor hard on 9 Nov
PAUSE_S = 0.8          # settle at each cell: the drone arrives about 10 cm behind its setpoint
MIN_VBAT = 3.7         # V at rest
MIN_BS = 2             # base stations in use at the start
START_TOL = 0.15       # m from the first cell
YAW_TOL = 20.0         # degrees from nose along +y
FENCE_MARGIN = 0.3     # m outside the grid
CUBE_HALF = 1.5        # m: never leave the 3 x 3 x 3 m demo cube at the centre of the arena
CUBE_TOP = 3.0         # m above the floor
FENCE_Z = 1.5          # m above the start
MAX_JUMP = 0.25        # m between two samples
FALL_MARGIN = 0.20     # m below the target height
LINK_TIMEOUT = 0.8     # s with no position sample
MIN_SEP = 0.20         # m between two drones, in flight
MIN_PLAN_SEP = 0.30    # m: refuse plans that bring two drones closer than this


class Abort(Exception):
    pass


def cell_xy(grid, cell):
    return ((cell[0] - (grid['rows'] - 1) / 2) * grid['cell_m'], (cell[1] - (grid['cols'] - 1) / 2) * grid['cell_m'])


def plan_paths(plan):
    return [[cell_xy(plan['grid'], c) for c in path] for path in plan['paths']]


def min_separation(paths):
    """Closest any two straight-line, same-time paths come (m)."""
    s = np.linspace(0, 1, 41)[:, None]
    best = math.inf
    for a, b in itertools.combinations(np.array(paths, float), 2):
        for t in range(len(a) - 1):
            d = (a[t] - b[t]) + ((a[t + 1] - a[t]) - (b[t + 1] - b[t])) * s
            best = min(best, float(np.linalg.norm(d, axis=1).min()))
    return best


def step_time(points_from, points_to):
    return max(MIN_MOVE_S, max(math.dist(a, b) for a, b in zip(points_from, points_to)) / SPEED)


def describe(x, y):
    side = 'centre line' if abs(x) < 1e-6 else f"{abs(x):.1f} m to the drone's {'right' if x > 0 else 'left'}"
    along = 'on the middle line' if abs(y) < 1e-6 else f"{abs(y):.1f} m {'forward' if y > 0 else 'backward'}"
    return f'x={x:+.1f} y={y:+.1f} ({side}, {along})'


class TeamDrone:
    def __init__(self, name, robot, path, scf):
        self.name, self.robot, self.path, self.scf = name, robot, path, scf
        self.cf = scf.cf
        self.hl = self.cf.high_level_commander
        self.start = None
        self.flog = None
        self.latest = None
        self.last_sample = None

    def preflight(self):
        """None if ready, else the reason."""
        cf = self.cf
        if not (dc.has_param(cf, 'deck.bcLighthouse4') and int(cf.param.get_value('deck.bcLighthouse4')) == 1):
            return 'no Lighthouse deck'
        vbat = dc.battery_voltage(self.scf)
        if vbat is not None and vbat < MIN_VBAT:
            return f'battery low ({vbat:.2f} V, need {MIN_VBAT})'
        st = dc.lighthouse_status(self.scf)
        if len(st['active']) < MIN_BS:
            return f"only {len(st['active'])} base station(s) in use, need {MIN_BS}"
        if not dc.reset_and_wait_for_estimator(self.scf):
            return 'position estimate not stable'
        x, y, z = dc.current_position(self.scf)
        if any(map(math.isnan, (x, y, z))) or abs(z) > 0.4:
            return f'start position makes no sense ({x:+.2f}, {y:+.2f}, {z:+.2f}); power-cycle it'
        off = math.dist((x, y), self.path[0])
        if off > START_TOL:
            return f'{off * 100:.0f} cm from its first cell; it reads ({x:+.2f}, {y:+.2f}), should be {describe(*self.path[0])}'
        yaw = dc.read_once(self.scf, ['stabilizer.yaw']).get('stabilizer.yaw')
        if yaw is None or abs((yaw - 90 + 180) % 360 - 180) > YAW_TOL:
            return f'heading {yaw} degrees; the nose must point along +y (90)'
        self.start = (x, y, z)
        return None


class Team:
    """Safety state and commands for all the drones together."""

    def __init__(self, drones, plan, height):
        self.drones, self.height = drones, height
        g = plan['grid']
        self.hx = min(g['rows'] * g['cell_m'] / 2 + FENCE_MARGIN, CUBE_HALF)
        self.hy = min(g['cols'] * g['cell_m'] / 2 + FENCE_MARGIN, CUBE_HALF)
        self.abort = threading.Event()
        self.reason = None
        self.in_air = False   # True from the end of takeoff until landing starts
        self.stop_monitor = threading.Event()
        self.rescue = None    # fn(name, z0, land_s): reconnect to a drone whose link died, and land it
        self.plan_path = None
        self.cells = plan['paths']
        self.up_s = max(2.0, height / CLIMB_SPEED)
        self.land_s = max(2.5, height / DESCENT_SPEED)

    def trip(self, why):
        if not self.abort.is_set():
            self.reason = why
            print(f'\n!! {why}')
            self.abort.set()

    def attach(self, d, flog_cls):
        d.flog = flog_cls(d.cf, f'{d.name}_team_r{d.robot}', d.start,
                          params={'robot': d.robot, 'height': self.height, 'speed': SPEED, 'pause': PAUSE_S,
                                  'plan': self.plan_path, 'path_cells': self.cells[d.robot]})

        def on_pos(x, y, z):
            prev = d.latest
            d.latest, d.last_sample = (x, y, z), time.time()
            if prev is not None and math.dist(prev, (x, y, z)) > MAX_JUMP:
                self.trip(f'{d.name}: position jumped')
            if abs(x) > self.hx or abs(y) > self.hy or z - d.start[2] > FENCE_Z:
                self.trip(f'{d.name}: left the grid at ({x:+.2f}, {y:+.2f}, {z:+.2f})')
            if self.in_air and z < d.start[2] + self.height - FALL_MARGIN:
                self.trip(f'{d.name}: {z:.2f} m high, too far below its target height')

        d.flog.listeners.append(on_pos)

    def monitor(self):
        while not self.stop_monitor.wait(0.1):
            now = time.time()
            for d in self.drones:
                if d.last_sample is not None and now - d.last_sample > LINK_TIMEOUT:
                    self.trip(f'{d.name}: no position data for {now - d.last_sample:.1f} s (link lost?)')
            if self.in_air:
                for a, b in itertools.combinations(self.drones, 2):
                    if a.latest and b.latest and math.dist(a.latest[:2], b.latest[:2]) < MIN_SEP:
                        self.trip(f'{a.name} and {b.name} within {MIN_SEP * 100:.0f} cm')

    def n_steps(self):
        return len(self.drones[0].path)

    def goals(self, k):
        """Where each drone goes at step k. A live planner overrides this."""
        return [d.path[k] for d in self.drones]

    def wait(self, seconds):
        if self.abort.wait(seconds):
            raise Abort(self.reason)

    def land_all(self):
        self.in_air = False
        for d in self.drones:
            d.hl.land(d.start[2], self.land_s, yaw=dc.NOSE_YAW_RAD)

    def fly(self, flog_cls):
        for d in self.drones:
            self.attach(d, flog_cls)
            d.flog.start()
            if dc.has_param(d.cf, 'commander.enHighLevel'):
                d.cf.param.set_value('commander.enHighLevel', '1')
            d.cf.supervisor.send_arming_request(True)
        threading.Thread(target=self.monitor, daemon=True).start()
        time.sleep(1.0)
        steps = self.n_steps()
        try:
            self.wait(0)
            print(f'-> all take off to {self.height:.2f} m')
            for d in self.drones:
                x, y, z0 = d.start
                d.flog.mark('takeoff', (x, y, z0 + self.height))
                d.hl.takeoff(z0 + self.height, self.up_s, yaw=dc.NOSE_YAW_RAD)
            self.wait(self.up_s + 0.5)
            self.in_air = True
            here = [d.start[:2] for d in self.drones]
            for k in range(steps):
                goal = self.goals(k)
                dur = step_time(here, goal)
                print(f'-> step {k:2d}/{steps - 1}  ' + '  '.join(f'{d.name} ({g[0]:+.1f},{g[1]:+.1f})' for d, g in zip(self.drones, goal))
                      + f'  ({dur:.1f}s)')
                for d, g in zip(self.drones, goal):
                    d.flog.mark(f'cell {k}', (g[0], g[1], d.start[2] + self.height))
                    d.hl.go_to(g[0], g[1], d.start[2] + self.height, yaw=dc.NOSE_YAW_RAD, duration_s=dur, relative=False)
                self.wait(dur + PAUSE_S)
                here = goal
            print('-> all land where they are')
            for d in self.drones:
                d.flog.mark('land', (*here[self.drones.index(d)], d.start[2]))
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
            now = time.time()
            lost = [d for d in self.drones if d.last_sample is not None and now - d.last_sample > LINK_TIMEOUT]
            if self.rescue:
                for d in lost:
                    print(f'!! {d.name}: link lost in the air, reconnecting to land it', flush=True)
                    self.rescue(d.name, d.start[2], self.land_s)
            for d in self.drones:
                d.hl.stop()
                d.cf.supervisor.send_arming_request(False)
            time.sleep(0.3)
            for d in self.drones:
                d.flog.stop()
                if d.latest:
                    saved = d.flog.save(f'flight_{d.name}')[0]
                    print(f'{d.name}: last position ({d.latest[0]:+.2f}, {d.latest[1]:+.2f}) -> {saved}')

    def wait_landing(self):
        """Wait for the landing, cutting each drone's motors once it is within TOUCH_Z of the floor
        (10 Nov: cf2 touched down early, kept pushing for 1 s and hopped 20 cm across the floor)."""
        t0, cut = time.time(), set()
        while time.time() - t0 < self.land_s + 0.5 and len(cut) < len(self.drones):
            for d in self.drones:
                if d.name not in cut and d.latest and time.time() - t0 > 1.0 and d.latest[2] - d.start[2] < TOUCH_Z:
                    d.hl.stop()
                    d.cf.supervisor.send_arming_request(False)
                    cut.add(d.name)
                    d.flog.mark('touchdown', (d.latest[0], d.latest[1], d.start[2]))
            time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('plan')
    ap.add_argument('--assign', nargs='+', default=['cf1', 'cf2', 'cf3'], help="a drone per robot, '-' to leave one out")
    ap.add_argument('--height', type=float, default=0.4)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    paths = plan_paths(plan)
    if len(args.assign) != len(paths):
        sys.exit(f'The plan has {len(paths)} robots; give {len(paths)} names to --assign.')
    if args.height > FENCE_Z - 0.3 or args.height < 0.2:
        sys.exit('Keep --height between 0.2 and 1.2 m.')
    chosen = [(n, k) for k, n in enumerate(args.assign) if n != '-']
    sep = min_separation([paths[k] for _, k in chosen]) if len(chosen) > 1 else math.inf
    g = plan['grid']
    total = max(2.0, args.height / CLIMB_SPEED) + 0.5 + max(2.5, args.height / DESCENT_SPEED) + 0.5
    for t in range(len(paths[0])):
        before = [paths[k][max(t - 1, 0)] for _, k in chosen]
        after = [paths[k][t] for _, k in chosen]
        total += step_time(before, after) + PAUSE_S
    print(f"{g['rows']}x{g['cols']} cells of {g['cell_m']} m, {len(paths[0]) - 1} moves, "
          f"about {total:.0f} s in the air at {args.height:.2f} m")
    print(f'closest two drones in the plan: {sep * 100:.0f} cm (refused under {MIN_PLAN_SEP * 100:.0f} cm)')
    if sep < MIN_PLAN_SEP:
        sys.exit('ABORT: this plan brings two drones too close.')
    if max(abs(v) for k in [q for _, q in chosen] for p in paths[k] for v in p) > CUBE_HALF or args.height > CUBE_TOP:
        sys.exit('ABORT: this plan leaves the 3 x 3 x 3 m cube.')
    fence = min(g['rows'] * g['cell_m'] / 2 + FENCE_MARGIN, CUBE_HALF)
    print(f'Stays inside the 3 x 3 x 3 m cube; lands all if past |x| or |y| = {fence:.2f} m')
    print('Nose along +y on each first cell:')
    for n, k in chosen:
        print(f'  {n} (robot {k}): {describe(*paths[k][0])}')
    if args.dry_run:
        for t in range(len(paths[0])):
            print(f'  step {t:2d}  ' + '  '.join(f'{n} ({paths[k][t][0]:+.1f},{paths[k][t][1]:+.1f})' for n, k in chosen))
        return

    import cflib.crtp
    import drones as lab
    from flight_log import FlightLog
    from swarm_check import close_all, connect_all
    from swarm_fly import parallel

    cflib.crtp.init_drivers()
    print(f'Connecting to {[n for n, _ in chosen]}...')
    links, _ = connect_all({n: lab.URIS[n] for n, _ in chosen})
    try:
        missing = [n for n, _ in chosen if n not in links]
        if missing:
            sys.exit(f'ABORT: no answer from {missing}. Nothing flew.')
        team = [TeamDrone(n, k, paths[k], links[n]) for n, k in chosen]
        reasons = parallel(lambda d: d.preflight(), team)
        for d in team:
            state = f'NOT READY - {reasons[d]}' if reasons[d] else f'READY at ({d.start[0]:+.2f}, {d.start[1]:+.2f})'
            print(f'  {d.name}: {state}')
        if any(reasons.values()):
            sys.exit('\nABORT: every drone must be ready. Nothing flew.')
        if input(f'\nFly {[d.name for d in team]} together? Type yes: ').strip().lower() != 'yes':
            sys.exit('Not flying.')
        t = Team(team, plan, args.height)
        t.plan_path = args.plan

        def rescue(name, z0, land_s):
            from cflib.crazyflie import Crazyflie
            from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
            for attempt in range(10):
                try:
                    with SyncCrazyflie(lab.URIS[name], cf=Crazyflie(rw_cache='./cache')) as s:
                        for _ in range(3):
                            s.cf.high_level_commander.land(z0, land_s, yaw=dc.NOSE_YAW_RAD)
                            time.sleep(0.15)
                        time.sleep(land_s + 0.5)
                        s.cf.high_level_commander.stop()
                    print(f'{name}: landing command delivered after reconnecting', flush=True)
                    return
                except Exception as e:
                    print(f'{name}: reconnect {attempt + 1} failed: {str(e)[:70]}', flush=True)
                    time.sleep(1.0)
            print(f'!! {name}: COULD NOT RECONNECT. It may still be hovering. Keep clear, catch it or wait until '
                  f'the battery is empty.', flush=True)

        t.rescue = rescue
        t.fly(FlightLog)
    finally:
        close_all(links)


if __name__ == '__main__':
    try:
        main()
    except (Abort, KeyboardInterrupt):
        sys.exit(1)
