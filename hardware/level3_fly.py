"""Level 3 sim to real: the network runs ON the Crazyflie and sets the four motor forces.

    python hardware/level3_fly.py --policy policies/level3_run14/policy.npz --dry-run                  # simulated drone 
    python hardware/level3_fly.py --check --drone cf2                                  # motors off: is the level 3 firmware on it?
    python hardware/level3_fly.py --drone cf2 --mode hover                             # flight 
    python hardware/level3_fly.py --drone cf2 --mode square

Needs the level 3 firmware on the drone (firmware/level3/, see firmware/README.md). That firmware is the
drones' usual LED-quiet 2025.02 build plus an out-of-tree controller: the normal PID flies unless the
parameter l3.on is 1. This script selects that controller, takes off with the high-level commander under the
PID, switches the network on in the hover, flies the setpoints of --mode, switches it off and lands under the PID.

The drone hands back to the PID by itself if it is l3.maxErr (0.30 m) from the setpoint, tilts past 35 degrees,
spins faster than 20 rad/s or the network gives no number. The laptop also switches it off on Ctrl+C or when the
drone's data stops. Ctrl+C -> PID, land. Ctrl+C again -> motors cut.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so marlas/ and level1..3/ are found

NOSE_YAW_DEG = 90.0
OOT_CONTROLLER = 6        # ControllerTypeOot in controller.h (with CONFIG_CONTROLLER_OOT)
TRIPS = {1: 'too far from the setpoint', 2: 'tilted too far', 3: 'spinning too fast', 4: 'network output not a number',
         5: 'setpoint is not a position'}
MIN_VBAT = 3.8
STALE_S = 0.3
# Laptop failsafes while the network flies (same kinds of check as a ground-station safety monitor):
FLIGHT_VBAT, VBAT_S = 3.2, 0.5      # battery under load below this for 0.5 s
LH_LOST_S = 0.5                     # no base station in use for this long: the estimate is drifting
MAX_JUMP = 0.25                     # m between two 20 ms samples: broken estimate
FENCE = 0.6                         # m from the hover point in x or y, or 0.5 m above / 0.3 m below it


def goals(mode, hover):
    """(time from switch-on, go_to point, duration)."""
    if mode == 'hover':
        return []
    d = 0.25
    pts = [(d, 0), (d, d), (-d, d), (-d, -d), (d, -d), (0, 0)]
    return [(2.0 + 3.0 * k, hover + np.array([px, py, 0.0]), 2.5) for k, (px, py) in enumerate(pts)]


def dry_run(npz, mode, seconds, seed):
    """The onboard code (Python copy of the C file) flying a randomised simulated drone, in the real world frame."""
    import torch
    from level3.sim import Quad, qmul, axis_angle_q, qrot, FMAX
    from level3.onboard import Onboard
    psi = math.radians(NOSE_YAW_DEG)
    Rz = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1]])
    qz = axis_angle_q(torch.tensor([[0.0, 0, 1]]), torch.tensor([psi]))[0]
    q = Quad(1, seed, True, seconds + 1)
    q.reset(start=torch.tensor([[0.0, 0.0, 0.5]]))
    # the real handover comes from a steady PID hover: start level, still and on the setpoint (training starts are rougher)
    q.p[:] = q.ref
    q.v[:] = 0
    q.w[:] = 0
    q.q[:] = torch.tensor([1.0, 0, 0, 0])
    q.obuf[:] = q._obs_now()[:, None]
    print('randomised drone:', {k: round(float(v[0]), 4) for k, v in q.par.items()})
    ob = Onboard(npz)
    hover = np.array([0.0, 0.0, 0.5])
    pid_thrust = float((q.hover_action(torch.arange(1))[0] + 1) / 2 * FMAX)              # force that hovers
    x = (-0.067673604 + math.sqrt(0.067673604 ** 2 + 4 * 0.091492681 * pid_thrust)) / (2 * 0.091492681)
    ob.start(x * 65535)
    # setpoints in the heading frame (the sim's frame): the high-level commander's go_to, smoothed like target_velocity
    G = [(t, Rz.T @ g) for t, g, _ in goals(mode, Rz @ hover)] if mode != 'hover' else []
    errs = []
    for k in range(int(seconds / 0.01)):
        t = k * 0.01
        for tg, g in G:
            if t >= tg:
                q.set_goals(torch.tensor(g, dtype=torch.float32)[None])
        # what the drone's estimator would report, in the real frame
        pos, ref = Rz @ q.p[0].numpy(), Rz @ q.ref[0].numpy()
        vel, vref = Rz @ q.v[0].numpy(), Rz @ q.vref[0].numpy()
        quat = qmul(qz, q.q[0]).numpy()
        gyro = np.degrees(q.w[0].numpy())
        f = ob.step(pos, vel, quat, gyro, ref, vref)
        if f is None:
            print(f'  {t:.2f}s HANDED BACK: {TRIPS[ob.trip]}')
            break
        q.step(torch.tensor(2 * f / FMAX - 1, dtype=torch.float32)[None])
        errs.append(float(np.linalg.norm(pos - ref)))
        if k % 100 == 0:
            forces = ' '.join(f'{v:.3f}' for v in f)
            print(f'  {t:4.1f}s pos ({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:.2f}) error {100 * errs[-1]:4.1f} cm  forces {forces}')
    if errs:
        rms = np.sqrt(np.mean(np.square(errs)))
        print(f'simulated: RMS error {100 * rms:.1f} cm, worst {100 * max(errs):.1f} cm over {len(errs) / 100:.1f} s')


def has_l3(cf):
    toc = cf.param.toc.toc
    return 'l3' in toc and 'on' in toc['l3']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--policy')
    ap.add_argument('--drone', default='cf2')
    ap.add_argument('--mode', default='hover', choices=['hover', 'square'])
    ap.add_argument('--seconds', type=float, default=None)
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    seconds = a.seconds or (8.0 if a.mode == 'hover' else 21.0)
    if a.dry_run:
        if not a.policy:
            sys.exit('--policy policies/level3_run14/policy.npz is needed for a dry run')
        return dry_run(a.policy, a.mode, seconds, a.seed)
    if not 0.3 <= a.height <= 1.0:
        sys.exit('Keep --height between 0.3 and 1.0 m.')
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    import demo_common as dc
    import drones as lab
    cflib.crtp.init_drivers()
    with SyncCrazyflie(lab.URIS[a.drone], cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf
        hl = cf.high_level_commander
        if not has_l3(cf):
            sys.exit(f'{a.drone} does not have the level 3 firmware (no l3 parameters). Nothing flew.')
        if a.check:
            d = dc.read_once(scf, ['l3.active', 'l3.trip', 'pm.vbat'])
            print(f"{a.drone}: level 3 firmware present. l3.on={cf.param.get_value('l3.on')} active={d.get('l3.active')} "
                  f"last trip={d.get('l3.trip')} battery {d.get('pm.vbat', 0):.2f} V, controller={cf.param.get_value('stabilizer.controller')}")
            return
        vbat = dc.battery_voltage(scf)
        if vbat is not None and vbat < MIN_VBAT:
            sys.exit(f'battery low ({vbat:.2f} V). Nothing flew.')
        if len(dc.lighthouse_status(scf)['active']) < 2:
            sys.exit('fewer than 2 base stations in use. Nothing flew.')
        if not dc.reset_and_wait_for_estimator(scf):
            sys.exit('position estimate not stable. Nothing flew.')
        x0, y0, z0 = dc.current_position(scf)
        if abs(x0) > 0.8 or abs(y0) > 0.8:
            sys.exit(f'start ({x0:+.2f}, {y0:+.2f}) too close to the edge; put it nearer the middle.')
        hover = np.array([x0, y0, z0 + a.height])
        cf.param.set_value('l3.on', '0')
        cf.param.set_value('l3.yawDeg', str(NOSE_YAW_DEG))
        cf.param.set_value('stabilizer.controller', str(OOT_CONTROLLER))
        time.sleep(0.3)
        print(f'{a.drone}: {vbat:.2f} V at ({x0:+.2f}, {y0:+.2f}). PID takes off to {hover[2]:.2f} m, then the onboard network flies '
              f'{seconds:.0f} s of "{a.mode}", then the PID lands.')
        if input('Type yes to fly: ').strip().lower() != 'yes':
            cf.param.set_value('stabilizer.controller', '1')
            sys.exit('Not flying.')
        rec, last, t_on = [], {'t': time.time(), 'd': None}, None
        conf = LogConfig(name='l3', period_in_ms=20)
        for v, t in [('stateEstimateZ.x', 'int16_t'), ('stateEstimateZ.y', 'int16_t'), ('stateEstimateZ.z', 'int16_t'),
                     ('l3.active', 'uint8_t'), ('l3.trip', 'uint8_t'), ('l3.err', 'float'), ('l3.us', 'float'), ('pm.vbat', 'float'),
                     ('lighthouse.bsActive', 'uint16_t')]:
            conf.add_variable(v, t)
        fs = dict(low=None, nolh=None, prev=None, why=None)
        def failsafe(d, now):
            p = np.array([d['stateEstimateZ.x'], d['stateEstimateZ.y'], d['stateEstimateZ.z']]) / 1000.0
            if fs['prev'] is not None and np.linalg.norm(p - fs['prev']) > MAX_JUMP:
                return f'position jumped {np.linalg.norm(p - fs["prev"]):.2f} m'
            fs['prev'] = p
            dp = p - hover
            if abs(dp[0]) > FENCE or abs(dp[1]) > FENCE or dp[2] > 0.5 or dp[2] < -0.3:
                return f'left the box at ({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:.2f})'
            fs['low'] = (fs['low'] or now) if d['pm.vbat'] < FLIGHT_VBAT else None
            if fs['low'] and now - fs['low'] > VBAT_S:
                return f"battery {d['pm.vbat']:.2f} V"
            fs['nolh'] = (fs['nolh'] or now) if d['lighthouse.bsActive'] == 0 else None
            if fs['nolh'] and now - fs['nolh'] > LH_LOST_S:
                return 'no Lighthouse base station in use'
            return None
        def on_data(ts, d, _):
            now = time.time()
            last['t'], last['d'] = now, d
            rec.append(dict(t=now, **d))
            if t_on is not None and fs['why'] is None:
                fs['why'] = failsafe(d, now)
                if fs['why']:
                    cf.param.set_value('l3.on', '0')        # straight away, from the radio thread
        conf.data_received_cb.add_callback(on_data)
        cf.log.add_config(conf)
        conf.start()
        cf.supervisor.send_arming_request(True)
        time.sleep(0.5)
        reason = None
        try:
            hl.takeoff(hover[2], 2.5, yaw=math.radians(NOSE_YAW_DEG))
            time.sleep(3.0)
            hl.go_to(*hover, math.radians(NOSE_YAW_DEG), 1.0)
            time.sleep(1.5)
            print('-> network ON')
            cf.param.set_value('l3.on', '1')
            t_on = time.time()
            plan = goals(a.mode, hover)
            k = 0
            while time.time() - t_on < seconds:
                t = time.time() - t_on
                while k < len(plan) and t >= plan[k][0]:
                    hl.go_to(*plan[k][1], math.radians(NOSE_YAW_DEG), plan[k][2])
                    k += 1
                d = last['d']
                if fs['why']:
                    reason = fs['why']
                    break
                if time.time() - last['t'] > STALE_S:
                    reason = 'data from the drone stopped'
                    break
                if d and t > 0.5 and not d['l3.active']:
                    reason = f"drone handed back to the PID: {TRIPS.get(d['l3.trip'], d['l3.trip'])}"
                    break
                if d and int(t * 10) % 10 == 0:
                    print(f"  {t:4.1f}s ({d['stateEstimateZ.x'] / 1000:+.2f},{d['stateEstimateZ.y'] / 1000:+.2f},{d['stateEstimateZ.z'] / 1000:.2f}) "
                          f"error {100 * d['l3.err']:4.1f} cm, network {d['l3.us']:.0f} us, {d['pm.vbat']:.2f} V")
                time.sleep(0.1)
        except KeyboardInterrupt:
            reason = 'Ctrl+C'
        finally:
            cf.param.set_value('l3.on', '0')
            print('-> network OFF, PID flying' + (f'  ({reason})' if reason else ''))
            try:
                d = last['d']
                p = (d['stateEstimateZ.x'] / 1000, d['stateEstimateZ.y'] / 1000) if d else hover[:2]
                hl.go_to(p[0], p[1], hover[2], math.radians(NOSE_YAW_DEG), 1.0)
                time.sleep(1.2)
                hl.land(z0, max(2.5, a.height / 0.2), yaw=math.radians(NOSE_YAW_DEG))
                time.sleep(max(2.5, a.height / 0.2) + 0.5)
            except KeyboardInterrupt:
                cf.supervisor.send_emergency_stop()
                print('!! EMERGENCY STOP: motors cut')
            hl.stop()
            cf.supervisor.send_arming_request(False)
            conf.stop()
            cf.param.set_value('stabilizer.controller', '1')
    on = [r for r in rec if r['l3.active']]
    if on:
        e = np.array([r['l3.err'] for r in on])
        print(f'network flew {on[-1]["t"] - on[0]["t"]:.1f} s: RMS error {100 * np.sqrt(np.mean(e ** 2)):.1f} cm, worst {100 * e.max():.1f} cm, '
              f'network time {np.mean([r["l3.us"] for r in on]):.0f} us')
    stamp = time.strftime('%Y-%m-%d_%H%M%S')
    os.makedirs('flights', exist_ok=True)
    with open(f'flights/{stamp}_level3.json', 'w') as f:
        json.dump(dict(drone=a.drone, mode=a.mode, height=a.height, stopped=reason, samples=rec), f)
    print(f'saved flights/{stamp}_level3.json')


if __name__ == '__main__':
    main()
