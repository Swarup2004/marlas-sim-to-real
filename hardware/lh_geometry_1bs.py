"""OLD AXES: this tool makes the nose +x. Do not use it with the graph-paper axes; use lh_calibrate.py.

Set the Lighthouse geometry with a SINGLE base station.

The geometry wizard in this cfclient version ("Start Set Up") needs two base
stations in every sample, so it can't be used with one. This script uses the
classic single-base-station method instead:

  1. Put the Crazyflie FLAT on the floor where you want the origin (0,0,0).
  2. Point its nose (the front) roughly AT the base station. That direction
     becomes +x. Then: drone's LEFT = +y, drone's RIGHT = -y.
     (Required: with one base station the solver has two mirror solutions and
     picks the one in front of the nose.)
  3. Measure the height of the base station's front lens centre above the floor,
     then run:  python lh_geometry_1bs.py --bs-height 1.35
     (--bs-height fixes the distance, which is the least accurate part with one
     base station. The direction is measured very accurately.)
  4. Keep the drone still while 200 samples are collected (about 5 seconds).

The base station pose is computed from the 4 deck sensors (IPPE solver from
cflib) and written + stored permanently on the Crazyflie.

Redo this every time the base station is moved or bumped.
"""
import argparse
import sys
import threading

import numpy as np
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import LighthouseBsGeometry
from cflib.crazyflie.mem import LighthouseMemHelper
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.localization import LhDeck4SensorPositions
from cflib.localization import LighthouseConfigWriter
from cflib.localization import LighthouseSweepAngleAverageReader
from cflib.localization.lighthouse_cf_pose_sample import LhCfPoseSample

import demo_common as dc

DECK_HEIGHT = 0.03  # m, deck sensors above the floor when the Crazyflie sits on it


def collect_angles(cf, samples=200, timeout=20.0):
    done = threading.Event()
    result = {}

    def ready(averages):
        result.update(averages)
        done.set()

    reader = LighthouseSweepAngleAverageReader(cf, ready)
    reader.nr_of_samples_required = samples  # more averaging -> less noise
    reader.start_angle_collection()
    if not done.wait(timeout):
        reader.stop_angle_collection()
        return None
    return result


def solve_bs_pose(bs_id, vectors):
    """Return the base station pose in the Crazyflie (= world) frame.

    IPPE gives two mirror solutions. With a 3 cm sensor pattern the "best fit"
    is often the wrong one (tested: ~43% wrong at 0.01 deg noise), so instead we
    pick the one in front of the nose (largest x), which is always right as long
    as the nose points at the base station.
    """
    sample = LhCfPoseSample({bs_id: vectors})
    sample.augment_with_ippe(LhDeck4SensorPositions.positions)
    return max(sample.ippe_solutions[bs_id], key=lambda pose: pose.translation[0])


def read_back_geos(cf, timeout=10.0):
    done = threading.Event()
    result = {}
    LighthouseMemHelper(cf).read_all_geos(lambda geos: (result.update(geos), done.set()))
    return result if done.wait(timeout) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uri', default=None, help='Crazyflie URI (default: scan)')
    ap.add_argument('--bs-height', type=float, default=None,
                    help='measured height of the base station lens above the floor [m]')
    ap.add_argument('--yes', action='store_true', help="don't ask before writing to the Crazyflie")
    args = ap.parse_args()

    uri = dc.find_uri(args.uri)
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf
        print(f'Connected to {uri}')
        print('Make sure the Crazyflie is FLAT on the floor at the origin, nose pointing AT the base station.')
        print('Collecting sweep angles, keep it still...')
        angles = collect_angles(cf)
        if not angles:
            sys.exit('No sweep angles received. Is the base station on and in view of the deck?')

        geos = {}
        for bs_id, (count, vectors) in sorted(angles.items()):
            pose = solve_bs_pose(bs_id, vectors)
            t = np.array(pose.translation, dtype=float)
            print(f'\nBase station {bs_id + 1} (channel {bs_id + 1}), {count} samples:')
            print(f'  measured  x={t[0]:+.2f} m  y={t[1]:+.2f} m  z={t[2]:+.2f} m'
                  f'   (distance {np.linalg.norm(t):.2f} m)')
            if args.bs_height and t[2] > 0.2:
                # Keep the (accurate) direction, fix the (inaccurate) range with the known height.
                scale = (args.bs_height - DECK_HEIGHT) / t[2]
                t = t * scale
                print(f'  corrected with --bs-height {args.bs_height:.2f} (range x{scale:.2f}):')
                print(f'            x={t[0]:+.2f} m  y={t[1]:+.2f} m  z={t[2]:+.2f} m'
                      f'   (distance {np.linalg.norm(t):.2f} m)')
                if abs(scale - 1) > 0.35:
                    print('  WARNING: big correction. Double-check the height you measured.')
            x, y, z = t
            print('  -> Check with a tape measure: z should be close to the mounting height,'
                  ' distance close to the real distance.')
            if x < 0.3 or z < 0.2:
                print('  WARNING: this does not look right. Is the drone flat, at the origin, and is its'
                      ' nose pointing at the base station? Fix it and run again.')
            geo = LighthouseBsGeometry()
            geo.origin = [float(v) for v in t]
            geo.rotation_matrix = [[float(v) for v in row] for row in pose.rot_matrix]
            geo.valid = True
            geos[bs_id] = geo

        if not args.yes and input('\nWrite this geometry to the Crazyflie? [y/N] ').strip().lower() != 'y':
            sys.exit('Not written.')

        written = threading.Event()
        LighthouseConfigWriter(cf).write_and_store_config(lambda success: written.set(), geos=geos)
        # cflib pads the write to 16 base station slots and reports "failed" when the
        # firmware supports fewer, even though our slot was written fine. So don't trust
        # that flag; read the geometry back and compare instead.
        if not written.wait(20.0):
            sys.exit('Writing the geometry timed out. Try again.')
        stored = read_back_geos(cf)
        for bs_id, geo in geos.items():
            got = (stored or {}).get(bs_id)
            if got is None or not got.valid or not np.allclose(got.origin, geo.origin, atol=1e-3):
                sys.exit(f'Geometry for base station {bs_id + 1} was NOT stored correctly. Try again.')
        print('Geometry written, stored and verified on the Crazyflie.')

        st = dc.lighthouse_status(scf, seconds=2.0)
        dc.print_lighthouse_status(st)
        dc.reset_and_wait_for_estimator(scf)
        x, y, z = dc.current_position(scf)
        print(f'Current position estimate: x={x:+.3f} y={y:+.3f} z={z:+.3f} (should be close to 0,0,0)')


if __name__ == '__main__':
    main()
