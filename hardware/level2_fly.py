"""Level 2 sim to real: a policy trained only in simulation flies one Crazyflie by tilt and thrust.

    python hardware/level2_fly.py --policy policies/level2_run4/policy.npz --dry-run              # simulated drone 
    python hardware/level2_fly.py --check-signs --drone cf2                        # motors OFF: tilt it by hand, check the signs
    python hardware/level2_fly.py --policy policies/level2_run4/policy.npz --drone cf2 --mode hover
    python hardware/level2_fly.py --policy policies/level2_run4/policy.npz --drone cf2 --mode square

Takeoff and landing use the firmware's high-level commander, as in every other script. In the air, the
laptop takes over: 50 times a second it reads position, velocity and tilt from the drone, runs the network
and sends roll, pitch, yaw rate and thrust (cflib send_setpoint). The firmware's position controller is
not used; its attitude controller still turns the asked tilt into motor commands.

Safety: if the drone is more than ABORT_ERR from where it should be, tilts past ABORT_TILT, leaves the box,
drops too low, or its state stops arriving, the laptop stops sending and the high-level commander lands it.
Ctrl+C -> land. Ctrl+C again -> motors cut.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so marlas/ and level1..3/ are found

# must match level2/sim.py
CTRL_DT = 0.02
TILT_MAX = math.radians(15)
U_NOM, U_RANGE = 0.70, 0.30
E_CLIP, I_CLIP = 0.5, 0.5
K_HIST = 5

# firmware sign conventions (checked on the ground with --check-signs before the first flight)
# The estimator logs pitch in the "legacy" sense (positive = nose up); the attitude setpoint uses positive = nose down.
LOG_PITCH_SIGN = -1      # forward tilt = LOG_PITCH_SIGN * stabilizer.pitch
LOG_ROLL_SIGN = 1        # right tilt   = LOG_ROLL_SIGN * stabilizer.roll
CMD_PITCH_SIGN = 1       # send pitch   = CMD_PITCH_SIGN * forward tilt
CMD_ROLL_SIGN = 1        # send roll    = CMD_ROLL_SIGN * right tilt
NOSE_YAW_DEG = 90.0      # nose along +y

ABORT_ERR = 0.30         # m from the reference point
ABORT_TILT = 25.0        # degrees
ABORT_YAW = 30.0         # degrees from nose +y
BOX = (1.3, 1.3, 1.4)    # |x|, |y| and height limit (m)
MIN_Z = 0.15             # m
STALE_S = 0.15           # s without a state sample
THRUST_CAP = 60000
MIN_VBAT = 3.7


def target_velocity(pos, goal, vmax, gain=2.0):
    v = (goal - pos) * gain
    sp = np.linalg.norm(v)
    return v * min(1.0, vmax / max(sp, 1e-9))


def world_tilt_from_log(roll_deg, pitch_deg, yaw_deg):
    """Logged attitude -> (tilt toward +x, tilt toward +y) in rad, world frame."""
    fwd = math.radians(LOG_PITCH_SIGN * pitch_deg)
    right = math.radians(LOG_ROLL_SIGN * roll_deg)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    # body forward = (c, s), body right = (s, -c)
    return fwd * c + right * s, fwd * s - right * c


def setpoint_from_world_tilt(tx, ty, yaw_deg):
    """World tilt (rad) -> (roll_deg, pitch_deg) for send_setpoint."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    fwd, right = tx * c + ty * s, tx * s - ty * c
    return CMD_ROLL_SIGN * math.degrees(right), CMD_PITCH_SIGN * math.degrees(fwd)


class NumpyPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.W = [(z[f'w{i}'], z[f'b{i}']) for i in range(3)]
        mine = np.array([CTRL_DT, TILT_MAX, U_NOM, U_RANGE, E_CLIP, I_CLIP, K_HIST])
        if 'consts' not in z or z['consts'].shape != mine.shape or not np.allclose(z['consts'], mine):
            sys.exit(f'{path} was trained with other settings than this script. Export it again with level2.export.')

    def act(self, o):
        h = np.asarray(o, np.float64)
        for w, b in self.W:
            h = np.tanh(h @ w.T + b)
        return h


class Pilot:
    """Builds the same observation as level2.sim from what the drone reports, and turns actions into setpoints."""

    def __init__(self, net, start, hover_thrust=U_NOM):
        self.net = net
        self.ref = np.array(start, float)
        self.goal = self.ref.copy()
        self.vref = np.zeros(3)
        self.vmax = 0.2
        self.integ = np.zeros(3)
        hover_action = float(np.clip((hover_thrust - U_NOM) / U_RANGE, -1, 1))
        self.hist = np.tile([0.0, 0.0, hover_action], (K_HIST, 1))   # same start as in the simulator
        self.log = []

    def step(self, pos, vel, tilt, t):
        self.vref = target_velocity(self.ref, self.goal, self.vmax)
        self.ref = self.ref + self.vref * CTRL_DT
        e = pos - self.ref
        self.integ = np.clip(self.integ + e * CTRL_DT, -I_CLIP, I_CLIP)
        o = np.concatenate([np.clip(e, -E_CLIP, E_CLIP), vel / 0.5, self.vref / 0.5, np.asarray(tilt) / TILT_MAX,
                            self.integ / I_CLIP, self.hist.ravel()])
        a = np.clip(self.net.act(o), -1, 1)
        self.hist = np.vstack([a, self.hist[:-1]])   # newest first
        tx, ty = a[0] * TILT_MAX, a[1] * TILT_MAX
        thrust = U_NOM + U_RANGE * a[2]
        self.log.append(dict(t=round(t, 3), pos=pos.round(4).tolist(), vel=vel.round(3).tolist(),
                             tilt=np.round(tilt, 4).tolist(), ref=self.ref.round(4).tolist(), act=a.round(4).tolist()))
        return tx, ty, thrust, float(np.linalg.norm(e))


def plan_goals(mode, start, seconds):
    """List of (time, goal). start = hover point."""
    s = np.array(start)
    if mode == 'hover':
        return [(0.0, s)]
    if mode == 'square':
        d = 0.25
        pts = [(d, 0), (d, d), (-d, d), (-d, -d), (d, -d), (0, 0)]
        return [(0.0, s)] + [(2.0 + 3.0 * k, s + np.array([px, py, 0.0])) for k, (px, py) in enumerate(pts)]
    raise ValueError(mode)


def dry_run(net, mode, seconds, seed):
    """The same Pilot code against the randomised simulator, through the same sign conversions."""
    import torch
    from level2.sim import Quad
    q = Quad(1, seed, True, seconds + 1)
    start = torch.tensor([[0.0, 0.0, 0.5]])
    q.reset(start=start)
    q.p[:] = start
    q.v[:] = 0
    pilot = Pilot(net, start[0].numpy(), float(q.par['hover'][0]))
    goals = plan_goals(mode, start[0].numpy(), seconds)
    errs = []
    print('randomised drone:', {k: round(float(v[0]), 3) for k, v in q.par.items()})
    for k in range(int(seconds / CTRL_DT)):
        t = k * CTRL_DT
        for tg, g in goals:
            if t >= tg:
                pilot.goal = g
        tx, ty = q.tilt[0].tolist()
        # what the drone would log, then what the flight code reads back
        yaw = NOSE_YAW_DEG
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        fwd, right = tx * c + ty * s, tx * s - ty * c
        roll_log, pitch_log = math.degrees(right) / LOG_ROLL_SIGN, math.degrees(fwd) / LOG_PITCH_SIGN
        tilt = world_tilt_from_log(roll_log, pitch_log, yaw)
        ctx, cty, thrust, err = pilot.step(q.p[0].numpy().astype(float), q.v[0].numpy().astype(float), tilt, t)
        roll, pitch = setpoint_from_world_tilt(ctx, cty, yaw)
        # and what the firmware would do with that setpoint, back in world terms
        fwd_c, right_c = math.radians(pitch / CMD_PITCH_SIGN), math.radians(roll / CMD_ROLL_SIGN)
        wtx, wty = fwd_c * c + right_c * s, fwd_c * s - right_c * c
        a = torch.tensor([[wtx / TILT_MAX, wty / TILT_MAX, (thrust - U_NOM) / U_RANGE]], dtype=torch.float32)
        _, _, crash, _ = q.step(a)
        errs.append(err)
        if crash[0]:
            print(f'  CRASH at {t:.2f} s')
            break
        if k % 50 == 0:
            p = q.p[0]
            print(f'  {t:4.1f}s pos ({p[0]:+.2f},{p[1]:+.2f},{p[2]:.2f})  error {100 * err:4.1f} cm  thrust {thrust:.2f}')
    print(f'simulated: RMS error {100 * np.sqrt(np.mean(np.square(errs))):.1f} cm, worst {100 * max(errs):.1f} cm')


class Link:
    """50-100 Hz state from the drone: position, velocity (compressed, mm), roll, pitch, yaw (deg)."""

    def __init__(self, cf):
        from cflib.crazyflie.log import LogConfig
        self.cf, self.state, self.t = cf, None, 0.0
        c = LogConfig(name='l2', period_in_ms=10)
        for v in ('stateEstimateZ.x', 'stateEstimateZ.y', 'stateEstimateZ.z', 'stateEstimateZ.vx', 'stateEstimateZ.vy', 'stateEstimateZ.vz'):
            c.add_variable(v, 'int16_t')
        for v in ('stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw'):
            c.add_variable(v, 'float')
        c.data_received_cb.add_callback(self._on)
        cf.log.add_config(c)
        self.conf = c

    def _on(self, ts, d, _):
        self.state = (np.array([d['stateEstimateZ.x'], d['stateEstimateZ.y'], d['stateEstimateZ.z']]) / 1000.0,
                      np.array([d['stateEstimateZ.vx'], d['stateEstimateZ.vy'], d['stateEstimateZ.vz']]) / 1000.0,
                      d['stabilizer.roll'], d['stabilizer.pitch'], d['stabilizer.yaw'])
        self.t = time.time()

    def start(self):
        self.conf.start()

    def stop(self):
        self.conf.stop()


def check_signs(scf):
    """Motors off. The user tilts the drone by hand; we print how the flight code reads it."""
    link = Link(scf.cf)
    link.start()
    time.sleep(0.5)
    print('Motors stay OFF. Hold the drone and tilt it: nose down (it should read +y), then right side down (it should read +x).')
    print('Nose along +y means "right side" is the +x side. Ctrl+C to stop.\n')
    try:
        while True:
            if link.state:
                _, _, r, p, y = link.state
                tx, ty = world_tilt_from_log(r, p, y)
                lean = '+y' if ty > 0.1 else '-y' if ty < -0.1 else '  '
                lean2 = '+x' if tx > 0.1 else '-x' if tx < -0.1 else '  '
                print(f'\r  roll {r:+6.1f}  pitch {p:+6.1f}  yaw {y:+6.1f}  ->  leaning toward x {math.degrees(tx):+5.1f} deg, y {math.degrees(ty):+5.1f} deg   {lean2} {lean}   ', end='', flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        link.stop()


def fly(scf, net, mode, seconds, height, name):
    import demo_common as dc
    cf = scf.cf
    hl = cf.high_level_commander
    vbat = dc.battery_voltage(scf)
    if vbat is not None and vbat < MIN_VBAT:
        sys.exit(f'battery low ({vbat:.2f} V). Nothing flew.')
    st = dc.lighthouse_status(scf)
    if len(st['active']) < 2:
        sys.exit(f"only {len(st['active'])} base station(s) in use. Nothing flew.")
    if not dc.reset_and_wait_for_estimator(scf):
        sys.exit('position estimate not stable. Nothing flew.')
    x0, y0, z0 = dc.current_position(scf)
    if abs(x0) > 0.8 or abs(y0) > 0.8:
        sys.exit(f'start ({x0:+.2f}, {y0:+.2f}) is too close to the edge for the square; put it nearer the middle.')
    hover = np.array([x0, y0, z0 + height])
    print(f'{name}: {vbat:.2f} V, at ({x0:+.2f}, {y0:+.2f}), will hover at {hover[2]:.2f} m, '
          f'then {seconds:.0f} s of "{mode}" under the learned policy.')
    if input('Type yes to fly: ').strip().lower() != 'yes':
        sys.exit('Not flying.')
    link = Link(cf)
    link.start()
    if dc.has_param(cf, 'commander.enHighLevel'):
        cf.param.set_value('commander.enHighLevel', '1')
    cf.supervisor.send_arming_request(True)
    time.sleep(0.5)
    # thrust lock: the firmware ignores rpyt thrust until it has seen a zero; send it on the ground, then give control back
    for _ in range(5):
        cf.commander.send_setpoint(0, 0, 0, 0)
        time.sleep(0.02)
    cf.commander.send_notify_setpoint_stop()
    time.sleep(0.1)
    reason = None
    t0 = None
    pilot = Pilot(net, hover)
    try:
        hl.takeoff(hover[2], 2.5, yaw=math.radians(NOSE_YAW_DEG))
        time.sleep(3.0)
        hl.go_to(*hover, math.radians(NOSE_YAW_DEG), 1.0)
        time.sleep(1.5)
        # thrust the firmware needs to hover right now (battery, weight): the policy starts from it, as in training
        thr = [dc.read_once(scf, ['stabilizer.thrust'], 20).get('stabilizer.thrust') for _ in range(5)]
        thr = [v for v in thr if v]
        hover_thrust = (np.mean(thr) / 65535) if thr else U_NOM
        print(f'   hover thrust {hover_thrust:.2f} of full')
        pilot = Pilot(net, hover, hover_thrust)
        goals = plan_goals(mode, hover, seconds)
        print('-> learned policy in control')
        t0 = time.time()
        nxt = t0
        while True:
            t = time.time() - t0
            if t >= seconds:
                break
            if link.state is None or time.time() - link.t > STALE_S:
                reason = 'state stopped arriving'
                break
            pos, vel, r, p, yaw = link.state
            if abs(((yaw - NOSE_YAW_DEG) + 180) % 360 - 180) > ABORT_YAW:
                reason = f'heading {yaw:.0f} degrees'
                break
            if abs(r) > ABORT_TILT or abs(p) > ABORT_TILT:
                reason = f'tilted {max(abs(r), abs(p)):.0f} degrees'
                break
            if abs(pos[0]) > BOX[0] or abs(pos[1]) > BOX[1] or pos[2] > BOX[2] or pos[2] < MIN_Z:
                reason = f'outside the box at ({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f})'
                break
            for tg, g in goals:
                if t >= tg:
                    pilot.goal = g
            tx, ty, thrust, err = pilot.step(pos, vel, world_tilt_from_log(r, p, yaw), t)
            if err > ABORT_ERR:
                reason = f'{100 * err:.0f} cm from where it should be'
                break
            roll, pitch = setpoint_from_world_tilt(tx, ty, yaw)
            # yaw rate 0: the firmware holds the heading by rate only (its yaw-rate sign is not checked yet)
            cf.commander.send_setpoint(roll, pitch, 0.0, int(np.clip(thrust * 65535, 0, THRUST_CAP)))
            if len(pilot.log) % 50 == 1:
                print(f'  {t:4.1f}s pos ({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:.2f}) '
                      f'error {100 * err:4.1f} cm thrust {thrust:.2f}')
            nxt += CTRL_DT
            time.sleep(max(0.0, nxt - time.time()))
    except KeyboardInterrupt:
        reason = 'Ctrl+C'
    finally:
        cf.commander.send_notify_setpoint_stop()   # high-level commander takes over again
        if reason:
            print(f'!! {reason} -> landing')
        try:
            pos = link.state[0] if link.state else hover
            hl.go_to(pos[0], pos[1], hover[2], math.radians(NOSE_YAW_DEG), 1.0)
            time.sleep(1.0)
            hl.land(z0, max(2.5, height / 0.2), yaw=math.radians(NOSE_YAW_DEG))
            time.sleep(max(2.5, height / 0.2) + 0.5)
        except KeyboardInterrupt:
            cf.supervisor.send_emergency_stop()
            print('!! EMERGENCY STOP: motors cut')
        hl.stop()
        cf.supervisor.send_arming_request(False)
        link.stop()
    errs = [math.dist(s['pos'], s['ref']) for s in pilot.log]
    if errs:
        rms = np.sqrt(np.mean(np.square(errs)))
        print(f'policy flew {len(errs) * CTRL_DT:.1f} s: RMS error {100 * rms:.1f} cm, worst {100 * max(errs):.1f} cm')
    return pilot.log, reason


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--policy')
    ap.add_argument('--drone', default='cf2')
    ap.add_argument('--mode', default='hover', choices=['hover', 'square'])
    ap.add_argument('--seconds', type=float, default=None)
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--check-signs', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    seconds = a.seconds or (8.0 if a.mode == 'hover' else 21.0)
    if not a.check_signs:
        if not a.policy:
            sys.exit('--policy is needed')
        if a.policy.endswith('.pt'):
            sys.exit(f'Export first: python -m level2.export {a.policy}')
        net = NumpyPolicy(a.policy)
    if a.dry_run:
        return dry_run(net, a.mode, seconds, a.seed)
    if not 0.3 <= a.height <= 1.0:
        sys.exit('Keep --height between 0.3 and 1.0 m.')
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    import drones as lab
    cflib.crtp.init_drivers()
    with SyncCrazyflie(lab.URIS[a.drone], cf=Crazyflie(rw_cache='./cache')) as scf:
        if a.check_signs:
            return check_signs(scf)
        log, reason = fly(scf, net, a.mode, seconds, a.height, a.drone)
    stamp = time.strftime('%Y-%m-%d_%H%M%S')
    os.makedirs('flights', exist_ok=True)
    with open(f'flights/{stamp}_level2.json', 'w') as f:
        json.dump(dict(policy=a.policy, drone=a.drone, mode=a.mode, height=a.height, stopped=reason, samples=log), f)
    print(f'saved flights/{stamp}_level2.json')


if __name__ == '__main__':
    main()
