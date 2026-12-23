"""Give ONE Crazyflie its own radio address, so several can share one Crazyradio.

    python hardware/set_address.py 1        # -> radio://0/80/2M/E7E7E7E701
    python hardware/set_address.py 2        # -> ...02
    python hardware/set_address.py 3        # -> ...03

IMPORTANT: switch on only ONE drone that is still on the factory address
(E7E7E7E7E7) while you run this. If two drones answer on the same address,
both would receive the new setting / the link gets confused.

Use --from <uri> if the drone currently has some other address.
"""
import argparse
import sys
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import MemoryElement
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.utils.power_switch import PowerSwitch

import drones

SPEEDS = {'250K': 0, '1M': 1, '2M': 2}


def read_eeprom(cf):
    mems = cf.mem.get_mems(MemoryElement.TYPE_I2C)
    if not mems:
        sys.exit('No EEPROM found on this Crazyflie.')
    done = threading.Event()
    mems[0].update(lambda mem: done.set())
    if not done.wait(5):
        sys.exit('Could not read the EEPROM.')
    return mems[0]


def try_connect(uri, timeout=6.0):
    """True if a Crazyflie answers on this URI."""
    try:
        cf = Crazyflie(rw_cache='./cache')
        with SyncCrazyflie(uri, cf=cf):
            return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('number', type=int, help='drone number (1, 2, 3 ...)')
    ap.add_argument('--from', dest='src', default=drones.DEFAULT_URI, help='current URI of the drone')
    args = ap.parse_args()

    cflib.crtp.init_drivers()
    new_addr = drones.address(args.number)
    new_uri = drones.uri(args.number)

    if args.src != new_uri and try_connect(new_uri):
        sys.exit(f'Another drone already answers on {new_uri}. Switch it off first (or pick another number).')

    print(f'Connecting to {args.src} ...')
    try:
        scf = SyncCrazyflie(args.src, cf=Crazyflie(rw_cache='./cache'))
        scf.open_link()
    except Exception as e:
        sys.exit(f'No drone on {args.src} ({e}). Is it on? Use --from if it has another address.')

    try:
        mem = read_eeprom(scf.cf)
        el = mem.elements
        old_addr = el.get('radio_address')
        print(f"Current: channel {el['radio_channel']}, speed {el['radio_speed']}, "
              f"address {old_addr:010X}" if old_addr is not None else 'Current: (no address stored)')
        el['version'] = 1  # version 1 is the layout that includes the address
        el['radio_channel'] = drones.CHANNEL
        el['radio_speed'] = SPEEDS[drones.DATARATE]
        el['radio_address'] = new_addr
        el.setdefault('pitch_trim', 0.0)
        el.setdefault('roll_trim', 0.0)

        written = threading.Event()
        mem.write_data(lambda m, addr: written.set())
        if not written.wait(5):
            sys.exit('Writing the EEPROM timed out. Nothing changed until reboot - try again.')
        check = read_eeprom(scf.cf).elements
        if check.get('radio_address') != new_addr or check['radio_channel'] != drones.CHANNEL:
            sys.exit('EEPROM read-back does not match. Try again.')
        print(f'Stored new address {new_addr:010X} (channel {drones.CHANNEL}, {drones.DATARATE}).')
    finally:
        scf.close_link()

    # The new address is used after a reboot.
    print('Rebooting the drone ...')
    try:
        ps = PowerSwitch(args.src)
        ps.stm_power_cycle()
        ps.close()
    except Exception:
        print('Could not reboot over radio: switch the drone OFF and ON now.')
        input('Press Enter when it is back on...')
    time.sleep(4)

    if try_connect(new_uri):
        print(f'\nDONE: drone {args.number} now answers on {new_uri}')
        print(f'Put a label "{drones.DRONES.get(args.number, args.number)}" on it.')
    else:
        print(f'\nCould not reach it on {new_uri} yet. Switch it off and on, then run:'
              f'\n  python swarm_check.py')


if __name__ == '__main__':
    main()
