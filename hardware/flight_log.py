"""Records a flight: time, Lighthouse-estimated position and the PLANNED position
(the setpoint the drone's controller is steering to at that moment), plus the
waypoints the script commanded. Used by all the flight scripts.

Every flight is saved twice:
  <name>.csv / <name>.json                    (e.g. last_flight.csv, overwritten each flight)
  flights/<date>_<time>_<drone>.csv / .json   (kept forever, nothing gets lost)

Score a team flight with:  python hardware/team_report.py <date>_<time>
"""
import json
import math
import os
import time

from cflib.crazyflie.log import LogConfig

import demo_common as dc

EST = ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z')
SETPOINT = ('ctrltarget.x', 'ctrltarget.y', 'ctrltarget.z')
# Extra data for working out why a drone dropped. Saved as flights/<date>_<time>_<drone>_motors.csv.
EXTRA_MS = 100
EXTRA_GROUPS = (('motor.m1', 'motor.m2', 'motor.m3', 'motor.m4'),
                ('pm.vbat', 'stabilizer.thrust', 'supervisor.info', 'sys.isTumbled'))


class FlightLog:
    def __init__(self, cf, drone, start, params=None, period_ms=100):
        self.cf = cf
        self.drone = drone
        self.start_pos = tuple(start)
        self.params = params or {}
        self.rows = []          # (t, x, y, z, sx, sy, sz, phase)
        self.positions = []     # (x, y, z) - for the scripts' safety checks
        self.waypoints = []     # (t, label, (x, y, z))
        self.listeners = []     # fn(x, y, z) called on every sample
        self.phase = 'ground'
        self._t0_fw = None
        self._t0_wall = time.time()
        self.has_setpoint = all(dc.has_log(cf, v) for v in SETPOINT)
        self.conf = LogConfig(name='flight', period_in_ms=period_ms)
        for v in EST + (SETPOINT if self.has_setpoint else ()):
            self.conf.add_variable(v, 'float')
        self.conf.data_received_cb.add_callback(self._on_data)
        self.extra_rows = []
        self.extra_confs = []
        for k, group in enumerate(EXTRA_GROUPS):
            present = [v for v in group if dc.has_log(cf, v)]
            if present:
                c = LogConfig(name=f'extra{k}', period_in_ms=EXTRA_MS)
                for v in present:
                    c.add_variable(v)
                c.data_received_cb.add_callback(self._on_extra)
                self.extra_confs.append(c)

    def start(self):
        self.cf.log.add_config(self.conf)
        self.conf.start()
        for c in self.extra_confs:
            self.cf.log.add_config(c)
            c.start()

    def stop(self):
        for c in [self.conf] + self.extra_confs:
            try:
                c.stop()
            except Exception:
                pass

    def now(self):
        return time.time() - self._t0_wall

    def mark(self, label, target):
        """Call right before commanding a move: the phase name and its target."""
        self.phase = label
        self.waypoints.append((round(self.now(), 3), label, [float(v) for v in target]))

    def _on_extra(self, ts, d, _):
        self.extra_rows.append((round(time.time() - self._t0_wall, 3), ts, dict(d)))

    def _on_data(self, ts, d, _):
        if self._t0_fw is None:
            self._t0_fw = ts
            self._t0_wall = time.time()
        t = (ts - self._t0_fw) / 1000.0
        p = tuple(d[v] for v in EST)
        sp = tuple(d[v] for v in SETPOINT) if self.has_setpoint else (math.nan,) * 3
        self.rows.append((t, *p, *sp, self.phase))
        self.positions.append(p)
        for fn in self.listeners:
            fn(*p)

    def save(self, name='last_flight'):
        if not self.rows:
            return []
        os.makedirs('flights', exist_ok=True)
        stamp = time.strftime('%Y-%m-%d_%H%M%S')
        paths = []
        for base in (name, os.path.join('flights', f'{stamp}_{self.drone}')):
            with open(base + '.csv', 'w') as f:
                f.write('t,x,y,z,sp_x,sp_y,sp_z,phase\n')
                for t, x, y, z, sx, sy, sz, ph in self.rows:
                    f.write(f'{t:.3f},{x:.4f},{y:.4f},{z:.4f},{sx:.4f},{sy:.4f},{sz:.4f},{ph}\n')
            with open(base + '.json', 'w') as f:
                json.dump({'drone': self.drone, 'start': self.start_pos, 'params': self.params,
                           'waypoints': self.waypoints, 'has_setpoint': self.has_setpoint,
                           'saved': stamp}, f, indent=1)
            paths.append(base + '.csv')
        names = sorted({k for _, _, d in self.extra_rows for k in d})
        if names:
            with open(os.path.join('flights', f'{stamp}_{self.drone}_motors.csv'), 'w') as f:
                f.write('t,fw_ms,' + ','.join(names) + '\n')
                for t, ts, d in self.extra_rows:
                    f.write(f'{t},{ts},' + ','.join('' if k not in d else str(d[k]) for k in names) + '\n')
        return paths
