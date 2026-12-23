"""Fly ALL ready drones at the same time over ONE Crazyradio: each one takes off,
goes right, left, back to its centre and lands on its own start spot.

    python hardware/swarm_fly.py                  # every drone in drones.py that passes the checks
    python hardware/swarm_fly.py --only cf1 cf2   # just these
    python hardware/swarm_fly.py --height 0.4 --dist 0.3

A drone only flies if it has a Lighthouse deck, sees a base station, has a
stable position and battery >= 3.7 V. Drones without a deck stay on the ground
(and are listed with the reason). All drones move the same way at the same
time, so their spacing stays the same - start them at least 0.8 m apart.

Safety (for ALL drones together):
  * Ctrl+C          -> all land
  * Ctrl+C again    -> all motors cut
  * any drone leaves its 1 m safety box or its position jumps -> all land
"""
import argparse
import itertools
import math
import sys
import threading
import time

import cflib.crtp

import demo_common as dc
import drones
from flight_log import FlightLog
from swarm_check import close_all, connect_all

SPEED = 0.25
MIN_VBAT = 3.7
MIN_SPACING = 0.8   # m between drones at the start
FENCE_XY = 1.0
FENCE_Z = 1.5
MAX_JUMP = 0.25


class Abort(Exception):
    pass


class Flyer:
    def __init__(self, name, scf, abort):
        self.name, self.scf, self.cf = name, scf, scf.cf
        self.hl = self.cf.high_level_commander
        self.abort = abort
        self.track = []
        self.start = None
        self.flog = None

    def preflight(self):
        """Return None if ready to fly, else the reason why not."""
        cf = self.cf
        if not (dc.has_param(cf, 'deck.bcLighthouse4') and int(cf.param.get_value('deck.bcLighthouse4')) == 1):
            return 'no Lighthouse deck'
        vbat = dc.battery_voltage(self.scf)
        if vbat is not None and vbat < MIN_VBAT:
            return f'battery low ({vbat:.2f} V)'
        if not dc.lighthouse_status(self.scf)['active']:
            return 'no base station in use (geometry missing? run lh_copy_geometry.py)'
        if not dc.reset_and_wait_for_estimator(self.scf):
            return 'position estimate not stable'
        x, y, z = dc.current_position(self.scf)
        if abs(z) > 0.4 or abs(x) > 3 or abs(y) > 3 or any(map(math.isnan, (x, y, z))):
            return f'start position makes no sense ({x:+.2f}, {y:+.2f}, {z:+.2f}); power-cycle it'
        self.start = (x, y, z)
        return None

    def start_logging(self):
        x0, y0, z0 = self.start
        self.flog = FlightLog(self.cf, self.name, self.start)
        self.track = self.flog.positions

        def on_pos(*p):
            jumped = len(self.track) > 1 and math.dist(self.track[-2], p) > MAX_JUMP
            if jumped or math.hypot(p[0] - x0, p[1] - y0) > FENCE_XY or p[2] - z0 > FENCE_Z:
                if not self.abort.is_set():
                    print(f'\n!! {self.name}: position left its safety box or jumped')
                self.abort.set()

        self.flog.listeners.append(on_pos)
        self.flog.start()

    def arm(self, on):
        if on and dc.has_param(self.cf, 'commander.enHighLevel'):
            self.cf.param.set_value('commander.enHighLevel', '1')
        self.cf.supervisor.send_arming_request(on)

    def target(self, dx, dy, h):
        x0, y0, z0 = self.start
        return (x0 + dx, y0 + dy, z0 + h)

    def mark(self, label, target):
        if self.flog:
            self.flog.mark(label, target)

    def save(self):
        if self.flog:
            self.flog.stop()
        if self.track:
            x0, y0, _ = self.start
            xe, ye, _ = self.track[-1]
            print(f'{self.name}: landed {math.hypot(xe - x0, ye - y0) * 100:.1f} cm from its start spot'
                  f' -> {self.flog.save(f"flight_{self.name}")[0]}')


def parallel(func, items):
    """Run func(item) for every item in parallel threads, return {item: result}."""
    results = {}
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, func(i)), daemon=True) for i in items]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=None, help='names from drones.py')
    ap.add_argument('--height', type=float, default=0.4)
    ap.add_argument('--dist', type=float, default=0.3)
    args = ap.parse_args()
    if args.dist > FENCE_XY - 0.2 or args.height > FENCE_Z - 0.3:
        sys.exit(f'Keep --dist <= {FENCE_XY - 0.2:.1f} and --height <= {FENCE_Z - 0.3:.1f}')

    names = args.only or list(drones.URIS)
    cflib.crtp.init_drivers()
    print(f'Connecting to {names} over one Crazyradio...')
    links, errors = connect_all({n: drones.URIS[n] for n in names})
    for n in names:
        if n not in links:
            print(f'  {n}: not found')
    abort = threading.Event()
    flyers = [Flyer(n, links[n], abort) for n in names if n in links]

    try:
        print('\nPre-flight checks (in parallel)...')
        reasons = parallel(lambda f: f.preflight(), flyers)
        ready = []
        for f in flyers:
            if reasons[f]:
                print(f'  {f.name}: stays on the ground - {reasons[f]}')
            else:
                print(f'  {f.name}: READY at ({f.start[0]:+.2f}, {f.start[1]:+.2f})')
                ready.append(f)
        if not ready:
            sys.exit('\nNo drone is ready to fly.')
        for a, b in itertools.combinations(ready, 2):
            d = math.hypot(a.start[0] - b.start[0], a.start[1] - b.start[1])
            if d < MIN_SPACING:
                sys.exit(f'\nABORT: {a.name} and {b.name} are only {d:.2f} m apart (need {MIN_SPACING} m).')
        if input(f'\nFly {[f.name for f in ready]}? [y/N] ').strip().lower() != 'y':
            sys.exit('Not flying.')

        fly(ready, abort, args.height, args.dist)
    finally:
        close_all(links)


def fly(ready, abort, height, dist):
    def wait(seconds):
        if abort.wait(seconds):
            raise Abort('a drone left its safety box')

    for f in ready:
        f.start_logging()
        f.arm(True)
    time.sleep(1.0)

    steps = [('RIGHT', dist, 0), ('LEFT', -dist, 0), ('back to centre', 0, 0)]
    try:
        print(f'-> all take off to {height:.2f} m')
        for f in ready:
            f.mark('takeoff', f.target(0, 0, height))
            f.hl.takeoff(f.target(0, 0, height)[2], 2.0, yaw=dc.NOSE_YAW_RAD)
        wait(2.5)
        last = (0, 0)
        for label, dx, dy in steps:
            dur = max(1.5, math.dist(last, (dx, dy)) / SPEED)
            print(f'-> all {label} ({dur:.1f}s)')
            for f in ready:
                f.mark(label, f.target(dx, dy, height))
                f.hl.go_to(*f.target(dx, dy, height), yaw=dc.NOSE_YAW_RAD, duration_s=dur, relative=False)
            wait(dur + 0.5)
            last = (dx, dy)
        print('-> all land on their start spots')
        for f in ready:
            f.mark('land', f.start)
            f.hl.land(f.start[2], 2.5, yaw=dc.NOSE_YAW_RAD)
        time.sleep(3.0)
    except BaseException as e:
        print(f'\n!! {type(e).__name__}: {e} -> ALL landing now  (Ctrl+C AGAIN = cut all motors)')
        try:
            for f in ready:
                f.hl.land(f.start[2], 2.5, yaw=dc.NOSE_YAW_RAD)
            time.sleep(3.0)
        except KeyboardInterrupt:
            for f in ready:
                f.cf.supervisor.send_emergency_stop()
            print('!! EMERGENCY STOP: all motors cut')
        raise
    finally:
        for f in ready:
            f.hl.stop()
            f.arm(False)
            f.save()


if __name__ == '__main__':
    try:
        main()
    except (Abort, KeyboardInterrupt):
        sys.exit(1)
