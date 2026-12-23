"""Copy the Lighthouse geometry from one drone to the others, so ALL drones use
the same coordinate system (same origin, same x/y directions).

Set up / calibrate the geometry on one drone first (lh_geometry_1bs.py or
lh_calibrate.py, using --uri of that drone), then:

    python hardware/lh_copy_geometry.py                 # cf1 -> every other drone with a Lighthouse deck
    python hardware/lh_copy_geometry.py --src cf2 --dst cf3

Redo this whenever the base station has been moved and re-calibrated.
"""
import argparse
import sys
import threading

import numpy as np
import cflib.crtp
from cflib.localization import LighthouseConfigWriter

import demo_common as dc
import drones
from lh_geometry_1bs import read_back_geos
from swarm_check import close_all, connect_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='cf1', help='drone to copy from (name in drones.py)')
    ap.add_argument('--dst', nargs='*', default=None, help='drones to copy to (default: all others)')
    args = ap.parse_args()
    dst = args.dst or [n for n in drones.URIS if n != args.src]

    cflib.crtp.init_drivers()
    links, _ = connect_all({n: drones.URIS[n] for n in [args.src] + dst})
    try:
        if args.src not in links:
            sys.exit(f'Source {args.src} not found. Is it on?')
        geos = {k: g for k, g in (read_back_geos(links[args.src].cf) or {}).items() if g.valid}
        if not geos:
            sys.exit(f'{args.src} has no valid geometry. Set it up first (lh_geometry_1bs.py --uri ...).')
        for k, g in geos.items():
            print(f'{args.src}: base station {k + 1} at {np.round(g.origin, 3)}')

        for name in dst:
            scf = links.get(name)
            if scf is None:
                print(f'{name}: not found, skipped')
                continue
            cf = scf.cf
            if not (dc.has_param(cf, 'deck.bcLighthouse4') and int(cf.param.get_value('deck.bcLighthouse4'))):
                print(f'{name}: no Lighthouse deck, skipped')
                continue
            done = threading.Event()
            LighthouseConfigWriter(cf).write_and_store_config(lambda ok: done.set(), geos=geos)
            done.wait(20)
            stored = read_back_geos(cf) or {}
            ok = all(k in stored and stored[k].valid and np.allclose(stored[k].origin, g.origin, atol=1e-3)
                     for k, g in geos.items())
            print(f"{name}: {'geometry copied and verified' if ok else 'FAILED - try again'}")
    finally:
        close_all(links)


if __name__ == '__main__':
    main()
