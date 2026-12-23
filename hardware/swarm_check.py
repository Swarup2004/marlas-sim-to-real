"""Connect to ALL drones in drones.py over ONE Crazyradio and check them. No flying.

    python hardware/swarm_check.py               # status table + blink each drone's LEDs in turn
    python hardware/swarm_check.py --prop-test   # also spin each drone's motors briefly (one by one)

For every drone it shows: connected?, battery, Lighthouse deck, base stations
in use, position. Then it blinks the LEDs of cf1, cf2, cf3 one after another
so you can see which physical drone is which.
"""
import argparse
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

import demo_common as dc
import drones


def connect_all(uris, timeout=10.0):
    """Open links in parallel. Returns {name: scf} for the drones that answered."""
    links = {}
    errors = {}

    def one(name, uri):
        try:
            scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache'))
            scf.open_link()
            links[name] = scf
        except Exception as e:
            errors[name] = str(e)

    threads = [threading.Thread(target=one, args=(n, u), daemon=True) for n, u in uris.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    return links, errors


def close_all(links):
    for scf in links.values():
        try:
            scf.close_link()
        except Exception:
            pass


def status(scf):
    cf = scf.cf
    s = {'battery': dc.battery_voltage(scf)}
    s['deck'] = dc.has_param(cf, 'deck.bcLighthouse4') and int(cf.param.get_value('deck.bcLighthouse4')) == 1
    if s['deck']:
        s.update(dc.lighthouse_status(scf, seconds=1.0))
        s['pos'] = dc.current_position(scf) if s['active'] else None
    return s


def blink(scf, seconds=2.0):
    cf = scf.cf
    if not dc.has_param(cf, 'led.bitmask'):
        return False
    t0 = time.time()
    on = True
    while time.time() - t0 < seconds:
        cf.param.set_value('led.bitmask', '255' if on else '128')  # 128 = override, all off
        on = not on
        time.sleep(0.25)
    cf.param.set_value('led.bitmask', '0')  # back to normal
    return True


def prop_test(scf, timeout=10.0):
    """Firmware's built-in propeller test: spins each motor briefly, reports pass/fail."""
    cf = scf.cf
    if not dc.has_param(cf, 'health.startPropTest'):
        return 'not supported by this firmware'
    cf.param.set_value('health.startPropTest', '1')
    time.sleep(timeout)
    res = dc.read_once(scf, ['health.motorPass'])
    if 'health.motorPass' not in res:
        return 'done (see cfclient console for details)'
    bits = int(res['health.motorPass'])
    return 'all 4 motors PASS' if bits == 0x0F else \
        'FAIL on motor(s) ' + ', '.join(f'M{i + 1}' for i in range(4) if not bits & (1 << i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prop-test', action='store_true', help='spin each drone\'s motors briefly')
    args = ap.parse_args()

    cflib.crtp.init_drivers()
    print(f'Connecting to {len(drones.URIS)} drones over one Crazyradio...')
    links, errors = connect_all(drones.URIS)

    try:
        print(f"\n{'drone':<6} {'uri':<30} {'link':<6} {'battery':<9} {'LH deck':<8} {'base st.':<9} position")
        for name, uri in drones.URIS.items():
            if name not in links:
                print(f'{name:<6} {uri:<30} {"NO":<6} -- not found ({errors.get(name, "timeout")[:40]})')
                continue
            s = status(links[name])
            bat = f"{s['battery']:.2f} V" if s['battery'] else '?'
            bs = str(s.get('active', '-')) if s['deck'] else '-'
            pos = s.get('pos')
            pos = f'({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f})' if pos else '-'
            print(f"{name:<6} {uri:<30} {'OK':<6} {bat:<9} {'yes' if s['deck'] else 'no':<8} {bs:<9} {pos}")

        print(f'\n{len(links)} of {len(drones.URIS)} drones connected on ONE radio.')
        if not links:
            print('None found. Is the Crazyradio plugged in, are the drones on, and do they have their'
                  ' addresses (python set_address.py <n>)?')
            return

        print('\nIdentify: blinking LEDs one drone at a time...')
        for name in links:
            print(f'  {name} blinking now', flush=True)
            if not blink(links[name]):
                print(f'  ({name}: LED control not supported)')

        if args.prop_test:
            print('\nPROPELLER TEST: motors will spin briefly. Keep hands away, drones flat on the floor.')
            if input('Start? [y/N] ').strip().lower() == 'y':
                for name, scf in links.items():
                    print(f'  {name}: {prop_test(scf)}', flush=True)
    finally:
        close_all(links)


if __name__ == '__main__':
    main()
