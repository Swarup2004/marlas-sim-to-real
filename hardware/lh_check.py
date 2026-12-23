"""Check (WITHOUT flying) that the Crazyflie sees both Lighthouse base stations
and has a stable position estimate. Prints a live position readout.

    python hardware/lh_check.py                 # auto-scan for the Crazyflie
    python hardware/lh_check.py --uri radio://0/80/2M/E7E7E7E7E7
"""
import argparse
import time

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger

import demo_common as dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uri', default=None, help='Crazyflie URI (default: scan)')
    ap.add_argument('--seconds', type=float, default=20, help='how long to print live position')
    ap.add_argument('--expect', type=int, default=2, help='base stations that should be seen')
    args = ap.parse_args()

    uri = dc.find_uri(args.uri)
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf
        print(f'\nConnected to {uri}')

        deck = dc.has_param(cf, 'deck.bcLighthouse4') and \
            int(cf.param.get_value('deck.bcLighthouse4')) == 1
        print(f"Lighthouse deck detected: {'YES' if deck else 'NO'}")
        if not deck:
            print('  -> No Lighthouse deck found. Check it is seated properly.')
            return

        vbat = dc.battery_voltage(scf)
        if vbat is not None:
            print(f"Battery: {vbat:.2f} V{'   <- LOW, swap before flying' if vbat < 3.7 else ''}")

        print('\nLighthouse status:')
        st = dc.lighthouse_status(scf)
        dc.print_lighthouse_status(st)
        n = len(st['active'])
        if n >= 1:
            print(f'  OK: {n} base station(s) in use.')
        elif st['receiving']:
            print('  WARNING: base station(s) received but not used -> geometry missing. Set it up with'
                  ' cfclient "Start set up" (2+ base stations), or python lh_calibrate.py calibrate')
        else:
            print('  WARNING: no base station received. Is it powered, warmed up (~30 s)'
                  ' and does it have a clear view of the deck?')
        if len(st['receiving']) < args.expect:
            print(f"  WARNING: {len(st['receiving'])} of {args.expect} base stations received. Is the other one"
                  ' powered and in view? If both are on but only one number shows, they share a channel:'
                  ' give each its own (cfclient Lighthouse tab -> Set BS Channel, over USB).')

        dc.reset_and_wait_for_estimator(scf)

        print(f'\nLive position for {args.seconds:.0f}s (move the drone by hand to show tracking):')
        conf = LogConfig(name='pos', period_in_ms=200)
        for v in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z', 'lighthouse.bsActive'):
            conf.add_variable(v)
        t0 = time.time()
        with SyncLogger(scf, conf) as logger:
            for _, d, _ in logger:
                bs = dc.base_stations_seen(d['lighthouse.bsActive'])
                print(f"  x={d['stateEstimate.x']:+.3f}  y={d['stateEstimate.y']:+.3f}  "
                      f"z={d['stateEstimate.z']:+.3f}   base stations: {bs}", flush=True)
                if time.time() - t0 > args.seconds:
                    break
        print('\nDone.')


if __name__ == '__main__':
    main()
