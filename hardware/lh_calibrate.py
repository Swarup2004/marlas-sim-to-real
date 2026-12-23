"""Accurate Lighthouse geometry from several MEASURED floor points, and a
verification of the accuracy afterwards.

Why: the one-shot setup (lh_geometry_1bs.py) only sees the 3 cm sensor pattern
of the deck, so the distance to the base station is poorly determined. Here the
drone is placed on points you measured with a tape (spread over ~1 m), and the
base station pose is solved by least squares over all of them. Works with one
base station (each base station is solved on its own, so two also works).

Floor marks (default 3x3 grid, 50 cm spacing, centre = origin):

        +y  (forward, the way the nose points)
         ^
   (-0.5,+0.5)  (0,+0.5)  (+0.5,+0.5)
   (-0.5, 0  )  (0, 0  )  (+0.5, 0  )  -> +x (to the drone's right)
   (-0.5,-0.5)  (0,-0.5)  (+0.5,-0.5)

At EVERY point the drone must sit flat with its nose pointing along +y (same
heading every time, parallel to your tape line) and its CENTRE on the mark.

    python hardware/lh_calibrate.py calibrate     # collect at each point, solve, write to drone
    python hardware/lh_calibrate.py verify        # put the drone on the marks, prints error in cm
    python hardware/lh_calibrate.py solve         # re-solve from saved calib_samples.json (no drone moves)
"""
import argparse
import json
import sys
import time

import numpy as np
import scipy.optimize
from scipy.spatial.transform import Rotation
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.mem import LighthouseBsGeometry
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger
from cflib.localization import LhDeck4SensorPositions
from cflib.localization import LighthouseConfigWriter
from cflib.localization.lighthouse_bs_vector import LighthouseBsVector, LighthouseBsVectors
from cflib.localization.lighthouse_cf_pose_sample import LhCfPoseSample

import demo_common as dc
from lh_geometry_1bs import collect_angles, read_back_geos

SAMPLES_FILE = 'calib_samples.json'
DEFAULT_POINTS = [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5),
                  (0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)]
SENSORS = LhDeck4SensorPositions.positions  # in the drone's own frame (x = nose, y = left)
DRONE_TO_WORLD = Rotation.from_euler('z', dc.NOSE_YAW_RAD).as_matrix()  # nose along world +y
WORLD_SENSORS = (DRONE_TO_WORLD @ np.asarray(SENSORS).T).T
BAD_POINT_MM = 25  # per-point fit error above this = point probably misplaced


def parse_points(text):
    if not text:
        return [(float(x), float(y), 0.0) for x, y in DEFAULT_POINTS]
    pts = []
    for p in text.split(';'):
        v = [float(a) for a in p.split(',')]
        pts.append((v[0], v[1], v[2] if len(v) > 2 else 0.0))
    return pts


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
def predict_angles(rotvec, t, points):
    """Angles (v1 horizontal, vertical) of every deck sensor at every point,
    for a base station with pose (R from rotvec, t). R maps BS frame -> world."""
    R = Rotation.from_rotvec(rotvec).as_matrix()
    out = []
    for p in points:
        for s in WORLD_SENSORS:
            v = R.T @ (np.asarray(p) + s - t)
            out.append((np.arctan2(v[1], v[0]), np.arctan2(v[2], v[0])))
    return np.array(out)


def initial_guesses(samples):
    """IPPE on each single sample gives 2 candidate poses; move them to the world
    frame using the known sample position. Several samples -> robust start."""
    guesses = []
    for p, angles in samples:
        vecs = LighthouseBsVectors([LighthouseBsVector(h, v) for h, v in angles])
        s = LhCfPoseSample({0: vecs})
        s.augment_with_ippe(SENSORS)
        for pose in s.ippe_solutions[0]:
            guesses.append((Rotation.from_matrix(DRONE_TO_WORLD @ pose.rot_matrix).as_rotvec(),
                            DRONE_TO_WORLD @ pose.translation + np.asarray(p)))
    return guesses


def solve_bs(samples):
    """samples: list of (point_xyz, [(h, v) x 4]). Returns (R, t, per-sample error in mm)."""
    points = [p for p, _ in samples]
    meas = np.array([a for _, angles in samples for a in angles])

    def residual(x):
        d = predict_angles(x[:3], x[3:], points) - meas
        return ((d + np.pi) % (2 * np.pi) - np.pi).ravel()

    best = None
    for rv, t in initial_guesses(samples):
        if t[2] <= 0:  # base station must be above the floor
            continue
        r = scipy.optimize.least_squares(residual, np.concatenate([rv, t]), loss='soft_l1', f_scale=0.002)
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError('No valid solution found')

    R = Rotation.from_rotvec(best.x[:3]).as_matrix()
    t = best.x[3:]
    # Per-sample error, as a distance at that point (angle error x range), in mm.
    res = residual(best.x).reshape(len(samples), -1)
    err_mm = [float(np.sqrt(np.mean(r ** 2)) * np.linalg.norm(np.asarray(p) - t) * 1000)
              for (p, _), r in zip(samples, res)]
    return R, t, err_mm


def report_and_make_geos(by_bs):
    geos = {}
    ok = True
    for bs_id, samples in sorted(by_bs.items()):
        if len(samples) < 4:
            print(f'Base station {bs_id + 1}: only {len(samples)} points with data, need >= 4. Skipped.')
            continue
        R, t, err_mm = solve_bs(samples)
        worst = int(np.argmax(err_mm))
        if len(samples) > 5 and err_mm[worst] > max(BAD_POINT_MM, 4 * np.median(err_mm)):
            p = samples[worst][0]
            print(f'\nPoint ({p[0]:+.2f}, {p[1]:+.2f}) does not fit ({err_mm[worst]:.0f} mm),'
                  ' probably misplaced. Dropping it and solving again.')
            samples = samples[:worst] + samples[worst + 1:]
            R, t, err_mm = solve_bs(samples)
        print(f'\nBase station {bs_id + 1}: position x={t[0]:+.3f} y={t[1]:+.3f} z={t[2]:+.3f} m'
              f'  (distance from origin {np.linalg.norm(t):.2f} m)')
        print('  Fit error per point (should be under ~20 mm):')
        for (p, _), e in zip(samples, err_mm):
            flag = '   <- CHECK this point (misplaced or nose not along +y?)' if e > BAD_POINT_MM else ''
            ok &= e <= BAD_POINT_MM
            print(f'    ({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f})  {e:5.1f} mm{flag}')
        geo = LighthouseBsGeometry()
        geo.origin = [float(v) for v in t]
        geo.rotation_matrix = [[float(v) for v in row] for row in R]
        geo.valid = True
        geos[bs_id] = geo
    return geos, ok


# ---------------------------------------------------------------------------
# Drone interaction
# ---------------------------------------------------------------------------
def write_geos(cf, geos):
    import threading
    written = threading.Event()
    LighthouseConfigWriter(cf).write_and_store_config(lambda success: written.set(), geos=geos)
    if not written.wait(20.0):
        sys.exit('Writing the geometry timed out. Try again.')
    stored = read_back_geos(cf) or {}
    for bs_id, geo in geos.items():
        got = stored.get(bs_id)
        if got is None or not got.valid or not np.allclose(got.origin, geo.origin, atol=1e-3):
            sys.exit(f'Geometry for base station {bs_id + 1} was NOT stored correctly. Try again.')
    print('\nGeometry written, stored and verified on the Crazyflie.')


def ask(prompt):
    return input(prompt).strip().lower()


def cmd_calibrate(args):
    points = parse_points(args.points)
    uri = dc.find_uri(args.uri)
    samples = []  # (point, {bs_id: [(h, v) x 4]})
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf
        print(f'Connected to {uri}\n')
        print('At every point: drone FLAT, centre on the mark, nose along +y (same heading every time).')
        print('Take your hands away and stand out of the line of sight before pressing Enter.\n')
        for i, p in enumerate(points):
            while True:
                a = ask(f'[{i + 1}/{len(points)}] Put the drone on x={p[0]:+.2f} y={p[1]:+.2f}'
                        f'{f" z={p[2]:+.2f}" if p[2] else ""}  then Enter (s = skip): ')
                if a == 's':
                    break
                time.sleep(0.5)
                angles = collect_angles(cf)
                if not angles:
                    print('  No sweep angles received - is the deck in view? Try again.')
                    continue
                data = {bs: [(v.lh_v1_horiz_angle, v.lh_v1_vert_angle) for v in vecs]
                        for bs, (_, vecs) in angles.items()}
                print(f'  OK, base station(s) seen: {[b + 1 for b in data]}')
                samples.append((p, data))
                break

        with open(SAMPLES_FILE, 'w') as f:
            json.dump([{'point': p, 'angles': {str(k): v for k, v in d.items()}} for p, d in samples], f)
        print(f'\nSamples saved to {SAMPLES_FILE}')

        geos, ok = report_and_make_geos(group_by_bs(samples))
        if not geos:
            sys.exit('Nothing to write.')
        if not ok:
            print('\nSome points fit badly. Best: redo the calibration with careful placement.')
        if ask('\nWrite this geometry to the Crazyflie? [y/N] ') != 'y':
            sys.exit('Not written.')
        write_geos(cf, geos)
        print('Next: python lh_calibrate.py verify')


def group_by_bs(samples):
    by_bs = {}
    for p, data in samples:
        for bs, angles in data.items():
            by_bs.setdefault(int(bs), []).append((tuple(p), angles))
    return by_bs


def cmd_solve(args):
    with open(SAMPLES_FILE) as f:
        samples = [(tuple(s['point']), s['angles']) for s in json.load(f)]
    geos, _ = report_and_make_geos(group_by_bs(samples))
    if not geos or ask('\nWrite this geometry to the Crazyflie? [y/N] ') != 'y':
        return
    uri = dc.find_uri(args.uri)
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        write_geos(scf.cf, geos)


def wait_still_position(scf, still_cm=1.0, still_s=1.5, timeout=15.0):
    conf = LogConfig(name='still', period_in_ms=100)
    for v in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z'):
        conf.add_variable(v, 'float')
    window = int(still_s * 10)
    pos = []
    t0 = time.time()
    with SyncLogger(scf, conf) as logger:
        for _, d, _ in logger:
            pos.append((d['stateEstimate.x'], d['stateEstimate.y'], d['stateEstimate.z']))
            pos = pos[-window:]
            if len(pos) == window and max(max(c) - min(c) for c in zip(*pos)) * 100 < still_cm:
                return np.mean(pos, axis=0)
            if time.time() - t0 > timeout:
                return np.mean(pos, axis=0)


def cmd_verify(args):
    points = parse_points(args.points)
    uri = dc.find_uri(args.uri)
    rows = []
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        print(f'Connected to {uri}')
        print('Put the drone on the ORIGIN mark first (nose along +y).')
        ask('Enter when ready: ')
        dc.reset_and_wait_for_estimator(scf)
        for i, p in enumerate(points):
            if i > 0 and ask(f'[{i + 1}/{len(points)}] Move the drone to x={p[0]:+.2f} y={p[1]:+.2f}'
                             f'{f" z={p[2]:+.2f}" if p[2] else ""}, hands away, Enter (s = skip): ') == 's':
                continue
            est = wait_still_position(scf)
            err = est - np.asarray(p)
            rows.append((p, est, err))
            print(f'  true ({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})  est ({est[0]:+.3f},{est[1]:+.3f},{est[2]:+.3f})'
                  f'  error {np.linalg.norm(err[:2]) * 100:4.1f} cm horizontal, {err[2] * 100:+4.1f} cm height')

    if rows:
        h = [np.linalg.norm(e[:2]) * 100 for _, _, e in rows]
        print(f'\nHorizontal error: mean {np.mean(h):.1f} cm, max {np.max(h):.1f} cm over {len(rows)} points')
        with open('verify_result.csv', 'w') as f:
            f.write('true_x,true_y,true_z,est_x,est_y,est_z\n')
            f.writelines(f'{p[0]},{p[1]},{p[2]},{e[0]:.4f},{e[1]:.4f},{e[2]:.4f}\n' for p, e, _ in rows)
        print('Saved to verify_result.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['calibrate', 'verify', 'solve'])
    ap.add_argument('--uri', default=None, help='Crazyflie URI (default: scan)')
    ap.add_argument('--points', default=None,
                    help='custom points "x,y[,z];x,y[,z];..." in metres (default: 3x3 grid, 50 cm)')
    args = ap.parse_args()
    {'calibrate': cmd_calibrate, 'verify': cmd_verify, 'solve': cmd_solve}[args.mode](args)


if __name__ == '__main__':
    main()
