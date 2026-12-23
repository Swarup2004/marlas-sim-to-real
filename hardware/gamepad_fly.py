"""Fly the Crazyflies with a PS5 (DualSense) controller - no cfclient needed.

    python hardware/gamepad_fly.py              # starts with cf1 (names in drones.py)
    python hardware/gamepad_fly.py --uri cf2
    python hardware/gamepad_fly.py --uri default   # drone still on the factory address E7E7E7E7E7

BUTTONS
  X  (cross)     take off (Lighthouse drone) / enable motors (drone without deck)
  O  (circle)    land
  [] (square)    EMERGENCY STOP - motors off immediately
  /\ (triangle)  RESET after a crash / emergency stop: reboots the drone over the
                 radio and reconnects by itself (~5 s). No need to touch the drone.
  L1 / R1        previous / next drone (cf1, cf2, cf3) - only while landed
  PS button      quit (lands first)

STICKS - drone WITH Lighthouse deck (assisted, it holds its position):
  left  up/down     climb / descend           left  left/right   turn
  right stick       move forward/back/left/right
  let go            it hovers where it is

STICKS - drone WITHOUT deck (manual - it will drift, keep it low!):
  left  up          thrust (stick centre = motors idle)
  left  left/right  turn
  right stick       tilt = fly forward/back/left/right

If the radio link drops, it reconnects automatically. If the controller
disconnects while flying, the drone lands (assisted) or stops (manual).
"""
import argparse
import math
import threading
import time

import sdl2

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.utils.power_switch import PowerSwitch

import demo_common as dc
import drones

RATE_HZ = 50
DEADZONE = 0.12
# assisted mode
MAX_V_XY = 0.5        # m/s
MAX_V_Z = 0.3         # m/s
MAX_YAW_RATE = 90.0   # deg/s
TAKEOFF_HEIGHT = 0.4  # m above start
MIN_HEIGHT, MAX_HEIGHT = 0.15, 1.2  # m above start
FENCE_XY = 1.5        # m from start -> auto land
MAX_JUMP = 0.25       # m between 100 ms samples -> auto land
# manual mode
MAX_TILT = 15.0       # deg
MAX_THRUST = 50000    # of 65535; keep it gentle


def deadzone(v):
    if abs(v) < DEADZONE:
        return 0.0
    return math.copysign((abs(v) - DEADZONE) / (1 - DEADZONE), v)


# ---------------------------------------------------------------------------
class Gamepad:
    """DualSense via SDL's game-controller API (button names, not raw numbers)."""
    CROSS = sdl2.SDL_CONTROLLER_BUTTON_A
    CIRCLE = sdl2.SDL_CONTROLLER_BUTTON_B
    SQUARE = sdl2.SDL_CONTROLLER_BUTTON_X
    TRIANGLE = sdl2.SDL_CONTROLLER_BUTTON_Y
    L1 = sdl2.SDL_CONTROLLER_BUTTON_LEFTSHOULDER
    R1 = sdl2.SDL_CONTROLLER_BUTTON_RIGHTSHOULDER
    PS = sdl2.SDL_CONTROLLER_BUTTON_GUIDE

    def __init__(self):
        sdl2.SDL_SetHint(sdl2.SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, b'1')
        sdl2.SDL_Init(sdl2.SDL_INIT_GAMECONTROLLER)
        self.pad = None
        self.name = None
        self._open_first()

    def _open_first(self):
        for i in range(sdl2.SDL_NumJoysticks()):
            if sdl2.SDL_IsGameController(i):
                self.pad = sdl2.SDL_GameControllerOpen(i)
                self.name = sdl2.SDL_GameControllerName(self.pad).decode()
                return True
        return False

    @property
    def connected(self):
        return bool(self.pad) and bool(sdl2.SDL_GameControllerGetAttached(self.pad))

    def poll(self):
        """Return the list of buttons pressed since the last poll."""
        pressed = []
        ev = sdl2.SDL_Event()
        while sdl2.SDL_PollEvent(ev):
            if ev.type == sdl2.SDL_CONTROLLERBUTTONDOWN:
                pressed.append(ev.cbutton.button)
            elif ev.type == sdl2.SDL_CONTROLLERDEVICEADDED and not self.connected:
                self._open_first()
        return pressed

    def sticks(self):
        """(left_x, left_y_up, right_x, right_y_up) in -1..1, with deadzone."""
        if not self.connected:
            return 0.0, 0.0, 0.0, 0.0

        def ax(a):
            return sdl2.SDL_GameControllerGetAxis(self.pad, a) / 32767.0
        return (deadzone(ax(sdl2.SDL_CONTROLLER_AXIS_LEFTX)), deadzone(-ax(sdl2.SDL_CONTROLLER_AXIS_LEFTY)),
                deadzone(ax(sdl2.SDL_CONTROLLER_AXIS_RIGHTX)), deadzone(-ax(sdl2.SDL_CONTROLLER_AXIS_RIGHTY)))

    def rumble(self, strength=0.5, ms=200):
        if self.connected:
            v = int(strength * 0xFFFF)
            sdl2.SDL_GameControllerRumble(self.pad, v, v, ms)


# ---------------------------------------------------------------------------
class DroneLink:
    """One Crazyflie connection that can reconnect and reboot itself."""

    def __init__(self, uri):
        self.uri = uri
        self.cf = None
        self.pos = None          # latest (x, y, z)
        self.prev_pos = None
        self.vbat = None
        self.has_deck = False
        self.bs_active = 0       # bitmask of base stations in use
        self.bs_seen_at = 0.0    # last time a base station was in use
        self._lost = threading.Event()

    @property
    def connected(self):
        return self.cf is not None and not self._lost.is_set()

    def connect(self, timeout=8.0):
        cf = Crazyflie(rw_cache='./cache')
        ok = threading.Event()
        cf.fully_connected.add_callback(lambda uri: ok.set())
        cf.connection_failed.add_callback(lambda uri, msg: ok.set())
        cf.connection_lost.add_callback(lambda uri, msg: self._lost.set())
        cf.disconnected.add_callback(lambda uri: self._lost.set())
        self._lost.clear()
        cf.open_link(self.uri)
        if not ok.wait(timeout) or not cf.is_connected():
            cf.close_link()
            return False
        self.cf = cf
        self.has_deck = dc.has_param(cf, 'deck.bcLighthouse4') and int(cf.param.get_value('deck.bcLighthouse4')) == 1
        self._start_log()
        return True

    def _start_log(self):
        conf = LogConfig(name='pad', period_in_ms=100)
        for v in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z', 'pm.vbat'):
            conf.add_variable(v, 'float')
        if self.has_deck and dc.has_log(self.cf, 'lighthouse.bsActive'):
            conf.add_variable('lighthouse.bsActive', 'uint16_t')

        def cb(ts, d, _):
            self.prev_pos = self.pos
            self.pos = (d['stateEstimate.x'], d['stateEstimate.y'], d['stateEstimate.z'])
            self.vbat = d['pm.vbat']
            self.bs_active = d.get('lighthouse.bsActive', 0)
            if self.bs_active:
                self.bs_seen_at = time.time()
        conf.data_received_cb.add_callback(cb)
        self.cf.log.add_config(conf)
        conf.start()

    def close(self):
        if self.cf is not None:
            try:
                self.cf.close_link()
            except Exception:
                pass
        self.cf = None
        self.pos = self.prev_pos = None

    def reboot(self):
        """Power-cycle the drone over the radio (clears crash / emergency-stop lock)."""
        self.close()
        try:
            ps = PowerSwitch(self.uri)
            ps.stm_power_cycle()
            ps.close()
            return True
        except Exception:
            return False

    def reset_estimator(self):
        """Reset the Kalman filter and wait until the logged position holds still."""
        cf = self.cf
        cf.param.set_value('stabilizer.estimator', '2')
        if dc.has_param(cf, 'lighthouse.method'):
            cf.param.set_value('lighthouse.method', '1')
        # Since 9 Nov the nose sits along +y (yaw 90 deg); left at 0 the estimator would believe it is along +x
        cf.param.set_value('kalman.initialYaw', str(dc.NOSE_YAW_RAD))
        time.sleep(0.1)
        cf.param.set_value('kalman.resetEstimation', '1')
        time.sleep(0.1)
        cf.param.set_value('kalman.resetEstimation', '0')
        # wait until the logged position holds still for 2 s
        hist = []
        t0 = time.time()
        while time.time() - t0 < 20:
            time.sleep(0.1)
            if self.pos:
                hist = (hist + [self.pos])[-20:]
                if len(hist) == 20 and max(max(c) - min(c) for c in zip(*hist)) < 0.015:
                    return True
        return False


# ---------------------------------------------------------------------------
class Pilot:
    """State machine: DISCONNECTED -> LANDED -> (TAKEOFF -> FLYING -> LANDING) / MANUAL -> LANDED.
    STOPPED after an emergency stop (press triangle to reset)."""

    def __init__(self, pad, names, start_name, link_factory=DroneLink, out=print):
        self.pad = pad
        self.names = names
        self.idx = names.index(start_name)
        self.link_factory = link_factory
        self.out = out
        self.link = None
        self.state = 'DISCONNECTED'
        self.next_try = 0.0
        self.start = None
        self.z_target = None
        self.quit = False

    @property
    def name(self):
        return self.names[self.idx]

    def say(self, msg):
        self.out(f'\n[{self.name}] {msg}')

    # --- connection -------------------------------------------------------
    def ensure_link(self):
        if self.link and self.link.connected:
            return True
        if self.state not in ('DISCONNECTED', 'STOPPED') and self.link is not None:
            self.say('radio link lost - reconnecting...')
            self.pad.rumble(1.0, 500)
        if self.link is not None:
            self.link.close()
        self.state = 'DISCONNECTED' if self.state != 'STOPPED' else 'STOPPED'
        if time.time() < self.next_try:
            return False
        self.link = self.link_factory(drones.URIS.get(self.name, self.name))
        if self.link.connect():
            self.state = 'LANDED'
            mode = 'assisted (Lighthouse deck)' if self.link.has_deck else 'MANUAL (no deck - it will drift)'
            self.say(f'connected - {mode}. Press X to fly.')
            self.pad.rumble(0.3, 150)
            return True
        self.next_try = time.time() + 2.0
        return False

    # --- buttons ----------------------------------------------------------
    def handle(self, button):
        P = Gamepad
        if button == P.SQUARE:
            self.emergency_stop()
        elif button == P.TRIANGLE:
            self.reset_drone()
        elif button == P.PS:
            self.say('quitting...')
            self.land_now()
            self.quit = True
        elif button in (P.L1, P.R1):
            self.switch(-1 if button == P.L1 else 1)
        elif not (self.link and self.link.connected):
            return
        elif button == P.CROSS and self.state == 'LANDED':
            self.takeoff()
        elif button == P.CROSS and self.state == 'STOPPED':
            self.say('drone is locked after the emergency stop - press TRIANGLE to reset it')
        elif button == P.CIRCLE and self.state in ('TAKEOFF', 'FLYING', 'MANUAL'):
            self.land_now()

    def emergency_stop(self):
        if self.link and self.link.connected:
            try:
                self.link.cf.supervisor.send_emergency_stop()
            except Exception:
                pass
        self.state = 'STOPPED'
        self.say('EMERGENCY STOP - motors off. Press TRIANGLE to reset the drone.')
        self.pad.rumble(1.0, 600)

    def reset_drone(self):
        if self.state in ('TAKEOFF', 'FLYING', 'MANUAL', 'LANDING'):
            self.say('land first (O) or emergency stop ([]) before resetting')
            return
        self.say('resetting: rebooting the drone over the radio...')
        link = self.link or self.link_factory(drones.URIS.get(self.name, self.name))
        if not link.reboot():
            self.say('could not reboot over radio - switch it off and on by hand')
        self.state = 'DISCONNECTED'
        self.next_try = time.time() + 3.0  # give it time to boot

    def switch(self, step):
        if self.state not in ('LANDED', 'DISCONNECTED', 'STOPPED'):
            self.say('land first before switching drone')
            return
        if self.link is not None:
            self.link.close()
            self.link = None
        self.idx = (self.idx + step) % len(self.names)
        self.state = 'DISCONNECTED'
        self.next_try = 0.0
        self.say('selected - connecting...')

    def takeoff(self):
        link = self.link
        if link.vbat is not None and link.vbat < 3.6:
            self.say(f'battery too low ({link.vbat:.2f} V) - swap it')
            return
        try:
            link.cf.supervisor.send_arming_request(True)
        except Exception:
            pass
        if link.has_deck:
            if not link.bs_active:
                self.say('no base station in use - not taking off (is it on and in view?)')
                return
            self.say('settling position estimate (keep still)...')
            if not link.reset_estimator() or link.pos is None:
                self.say('position not stable - not taking off (base station in view?)')
                return
            self.start = link.pos
            if abs(self.start[2]) > 0.4:
                self.say(f'start height {self.start[2]:+.2f} m makes no sense - press TRIANGLE to reset')
                return
            self.z_target = self.start[2]
            self.state = 'TAKEOFF'
            self.say('taking off')
        else:
            link.cf.commander.send_setpoint(0, 0, 0, 0)  # unlocks thrust
            self.state = 'MANUAL'
            self.say('MANUAL: push LEFT stick UP slowly for thrust. O = stop motors.')
        self.pad.rumble(0.4, 150)

    def land_now(self):
        if self.state in ('TAKEOFF', 'FLYING'):
            self.state = 'LANDING'
            self.say('landing')
        elif self.state == 'MANUAL':
            self.stop_motors()
            self.state = 'LANDED'
            self.say('motors stopped')

    def stop_motors(self):
        try:
            self.link.cf.commander.send_stop_setpoint()
            self.link.cf.commander.send_notify_setpoint_stop()
        except Exception:
            pass

    # --- every tick --------------------------------------------------------
    def tick(self, dt):
        for b in self.pad.poll():
            self.handle(b)
        if self.quit and self.state not in ('LANDING', 'TAKEOFF', 'FLYING'):
            return False
        if not self.ensure_link():
            return True
        cf = self.link.cf
        lx, ly, rx, ry = self.pad.sticks()

        if not self.pad.connected and self.state in ('TAKEOFF', 'FLYING'):
            self.say('controller disconnected - landing')
            self.state = 'LANDING'
        if not self.pad.connected and self.state == 'MANUAL':
            self.say('controller disconnected - motors stopped')
            self.stop_motors()
            self.state = 'LANDED'
            return True

        if self.state in ('TAKEOFF', 'FLYING', 'LANDING'):
            x0, y0, z0 = self.start
            pos = self.link.pos
            if self.state != 'LANDING' and pos is not None:
                jumped = self.link.prev_pos is not None and math.dist(pos, self.link.prev_pos) > MAX_JUMP
                lost_bs = time.time() - self.link.bs_seen_at > 1.0
                if lost_bs:
                    self.say('base station lost for > 1 s - landing')
                if lost_bs or jumped or math.hypot(pos[0] - x0, pos[1] - y0) > FENCE_XY:
                    self.say('left the safety area / position jumped - landing')
                    self.state = 'LANDING'
                    self.pad.rumble(1.0, 400)
            vx = vy = yaw = 0.0
            if self.state == 'TAKEOFF':
                self.z_target = min(self.z_target + 0.3 * dt, z0 + TAKEOFF_HEIGHT)
                if self.z_target >= z0 + TAKEOFF_HEIGHT - 1e-3:
                    self.state = 'FLYING'
                    self.say('flying - sticks to move, let go to hover, O to land')
            elif self.state == 'FLYING':
                vx, vy, yaw = ry * MAX_V_XY, -rx * MAX_V_XY, -lx * MAX_YAW_RATE
                self.z_target = min(max(self.z_target + ly * MAX_V_Z * dt, z0 + MIN_HEIGHT), z0 + MAX_HEIGHT)
            elif self.state == 'LANDING':
                self.z_target -= 0.25 * dt
                if self.z_target <= z0 + 0.03:
                    self.stop_motors()
                    self.state = 'LANDED'
                    self.say('landed')
                    return True
            cf.commander.send_hover_setpoint(vx, vy, yaw, self.z_target)

        elif self.state == 'MANUAL':
            thrust = int(max(0.0, ly) * MAX_THRUST)
            cf.commander.send_setpoint(rx * MAX_TILT, ry * MAX_TILT, lx * MAX_YAW_RATE, thrust)
        return True

    def status(self):
        p = self.link.pos if self.link and self.link.connected else None
        v = self.link.vbat if self.link and self.link.connected else None
        pos = f'pos ({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})' if p else 'pos -'
        bat = f'{v:.2f} V' if v else '-'
        return f'[{self.name}] {self.state:<12} battery {bat:<7} {pos}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--uri', default='cf1', help='drone to start with: cf1/cf2/cf3, "default" (factory address) or a full URI')
    args = ap.parse_args()

    pad = Gamepad()
    if not pad.connected:
        raise SystemExit('No PS5 controller found. Connect it (USB or Bluetooth) and try again.')
    print(f'Controller: {pad.name}')
    print(__doc__.split('BUTTONS', 1)[1].split('If the radio', 1)[0])

    cflib.crtp.init_drivers()
    names = list(drones.URIS)
    if args.uri == 'default':
        args.uri = drones.DEFAULT_URI
    if args.uri not in names:  # a full URI, e.g. a drone still on the factory address
        names.insert(0, args.uri)
    pilot = Pilot(pad, names, args.uri)
    last_status = 0.0
    try:
        while True:
            t = time.time()
            if not pilot.tick(1.0 / RATE_HZ):
                break
            if t - last_status > 0.5:
                print('\r' + pilot.status() + ' ' * 10, end='', flush=True)
                last_status = t
            time.sleep(max(0.0, 1.0 / RATE_HZ - (time.time() - t)))
    except KeyboardInterrupt:
        # Ctrl+C in the terminal also lands / stops
        if pilot.state in ('TAKEOFF', 'FLYING'):
            pilot.state = 'LANDING'
            print('\nCtrl+C - landing...')
            try:
                while pilot.state == 'LANDING':
                    pilot.tick(1.0 / RATE_HZ)
                    time.sleep(1.0 / RATE_HZ)
            except KeyboardInterrupt:
                pilot.emergency_stop()
        elif pilot.state == 'MANUAL':
            pilot.stop_motors()
    finally:
        if pilot.link:
            pilot.link.close()
        print('\nbye')


if __name__ == '__main__':
    main()
