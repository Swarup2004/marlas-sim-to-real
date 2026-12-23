"""Shared helpers for the Crazyflie + Lighthouse demo scripts."""
import math
import sys
import time

import cflib.crtp
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncLogger import SyncLogger

DEFAULT_URI = 'radio://0/80/2M/E7E7E7E7E7'

# World frame since 2026-11-09 (graph paper): x to the right, y forward, z up.
# The drone sits with its nose along +y, which is a yaw of +90 degrees.
NOSE_YAW_RAD = math.pi / 2


def find_uri(uri=None):
    """Return the given URI (or drone name from drones.py, e.g. "cf1"), or scan
    the factory address and the addresses in drones.py and return the drone found."""
    cflib.crtp.init_drivers()
    try:
        import drones
        names = drones.URIS
        addresses = [0xE7E7E7E7E7] + [drones.address(n) for n in drones.DRONES]
    except ImportError:
        names, addresses = {}, [0xE7E7E7E7E7]
    if uri:
        return names.get(uri, uri)
    print('Scanning for Crazyflies...')
    radios = []
    for attempt in range(3):  # a drone that was just switched on can be missed once
        radios = []
        for a in addresses:
            for f in cflib.crtp.scan_interfaces(a):
                if f[0].startswith('radio://') and f[0] not in radios:
                    radios.append(f[0])  # non-factory addresses come back with the address included
        if radios:
            break
        print('  nothing yet, scanning again...')
        time.sleep(1.0)
    if not radios:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone switched on?\n'
                 'Pass one with --uri cf1 (names in drones.py) or --uri radio://0/<ch>/2M/<address>')
    if len(radios) > 1:
        sys.exit(f'Several Crazyflies found: {radios}\nPick one with --uri (e.g. --uri cf1).')
    print(f'Found: {radios}  -> using {radios[0]}')
    return radios[0]


def has_log(cf, name):
    return cf.log.toc.get_element_by_complete_name(name) is not None


def has_param(cf, name):
    return cf.param.toc.get_element_by_complete_name(name) is not None


def read_once(scf, names, period_ms=100):
    """Read a set of log variables once and return them as a dict."""
    cf = scf.cf
    conf = LogConfig(name='once', period_in_ms=period_ms)
    present = [n for n in names if has_log(cf, n)]
    # Note: variables added without a type don't show up in conf.variables,
    # so check our own list.
    if not present:
        return {}
    for n in present:
        conf.add_variable(n)
    with SyncLogger(scf, conf) as logger:
        for _, data, _ in logger:
            return data
    return {}


def base_stations_seen(mask):
    """Turn a lighthouse bitmask into a list of base station numbers (1-based)."""
    return [i + 1 for i in range(16) if mask & (1 << i)]


def lighthouse_status(scf, seconds=1.5):
    """Sample the lighthouse bitmasks for a moment and combine them (a single
    sample right after connecting can still be 0)."""
    names = ['lighthouse.bsActive', 'lighthouse.bsReceive',
             'lighthouse.bsCalVal', 'lighthouse.bsGeoVal']
    conf = LogConfig(name='lh', period_in_ms=100)
    for n in names:
        if has_log(scf.cf, n):
            conf.add_variable(n)
    masks = dict.fromkeys(names, 0)
    t0 = time.time()
    with SyncLogger(scf, conf) as logger:
        for _, d, _ in logger:
            for n in d:
                masks[n] |= d[n]
            if time.time() - t0 > seconds:
                break
    return {
        'receiving': base_stations_seen(masks['lighthouse.bsReceive']),
        'active': base_stations_seen(masks['lighthouse.bsActive']),
        'calib_ok': base_stations_seen(masks['lighthouse.bsCalVal']),
        'geometry_ok': base_stations_seen(masks['lighthouse.bsGeoVal']),
    }


def battery_voltage(scf):
    return read_once(scf, ['pm.vbat']).get('pm.vbat')


def print_lighthouse_status(st):
    print(f"  Base stations receiving    : {st['receiving'] or 'none'}")
    print(f"  Base stations used (active): {st['active'] or 'none'}")
    print(f"  Calibration data valid     : {st['calib_ok'] or 'none'}")
    print(f"  Geometry data valid        : {st['geometry_ok'] or 'none'}")


def reset_and_wait_for_estimator(scf, timeout=20.0, still_cm=1.5, still_s=2.0):
    """Select the Kalman estimator, reset it and wait until the position settles.

    Two stages: the Kalman variances must converge, and then the position itself
    must stay within `still_cm` for `still_s` seconds. With a single base station
    the estimate can still wander ~10 cm for a few seconds after the variances
    have converged, so the second stage matters.
    """
    cf = scf.cf
    cf.param.set_value('stabilizer.estimator', '2')
    if has_param(cf, 'lighthouse.method'):
        # 1 = sweep angles fed into the Kalman filter; works with a single base
        # station (0 = crossing beam needs two).
        cf.param.set_value('lighthouse.method', '1')
    # The estimator starts from this heading; left at 0 it would believe the nose is along +x.
    cf.param.set_value('kalman.initialYaw', str(NOSE_YAW_RAD))
    time.sleep(0.1)
    cf.param.set_value('kalman.resetEstimation', '1')
    time.sleep(0.1)
    cf.param.set_value('kalman.resetEstimation', '0')

    print('Waiting for the position estimate to settle...')
    conf = LogConfig(name='var', period_in_ms=100)
    for v in ('kalman.varPX', 'kalman.varPY', 'kalman.varPZ',
              'stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z'):
        conf.add_variable(v, 'float')
    hist = {k: [1000.0] * 10 for k in ('x', 'y', 'z')}
    window = int(still_s * 10)  # samples at 100 ms
    positions = []
    variances_ok = False
    t0 = time.time()
    with SyncLogger(scf, conf) as logger:
        for _, data, _ in logger:
            if not variances_ok:
                for k, v in zip('xyz', ('kalman.varPX', 'kalman.varPY', 'kalman.varPZ')):
                    hist[k].append(data[v])
                    hist[k].pop(0)
                variances_ok = all(max(h) - min(h) < 0.001 for h in hist.values())
                if variances_ok:
                    print('  Kalman filter converged, checking the position holds still...')
            else:
                positions.append((data['stateEstimate.x'], data['stateEstimate.y'],
                                  data['stateEstimate.z']))
                positions = positions[-window:]
                if len(positions) == window:
                    spread = max(max(c) - min(c) for c in zip(*positions)) * 100
                    if spread < still_cm:
                        print(f'  Position estimate is stable (moved {spread:.1f} cm in {still_s:.0f} s).')
                        return True
            if time.time() - t0 > timeout:
                print('  Position estimate did NOT settle in time.'
                      ' Is the drone lying still? Is the base station steady?')
                return False


def current_position(scf):
    d = read_once(scf, ['stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z'])
    return d['stateEstimate.x'], d['stateEstimate.y'], d['stateEstimate.z']
