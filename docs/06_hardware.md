# 6. Hardware

## 6.1 What we have

- 4 Crazyflies with Lighthouse deck: cf1 to cf4. A flight uses 3.
- 1 Crazyradio for all of them: channel 80, 2 Mbit/s, addresses `E7E7E7E701` to `E7E7E7E704` ([`hardware/drones.py`](../hardware/drones.py)).
  Plug it **straight into the laptop**, not into a hub.
- Lighthouse V2 base stations.

| Station | Position (m) | Channel |
|---|---|---|
| 1, front | (-0.06, 2.95, 4.13) | 1 |
| 2, left | (-2.96, -0.14, 4.09) | 2 |
| 3, right | (2.77, 0.01, 2.87) | 3 |

Calibration of 29 November 2026: [`lighthouse_system_2026-11-29.yaml`](../hardware/lighthouse_system_2026-11-29.yaml). It is also stored on
the drones. A fourth station hangs loose at the back and is unplugged. **If somebody moves a station, the calibration is wrong.**
The flights of 10 November used stations 1 and 2.

## 6.2 Axes and marks

```
              station 1 (front)
                    ^ +y  (all noses point here)
                    |
station 2   cf1     cf2     cf3   station 3
          (-1,0)   (0,0)   (+1,0)  --> +x
```

(0, 0) is the middle of the flying area. The map is 2.5 x 2.5 m around it. Heading +y is 90°.

## 6.3 Before every session

1. Base stations on. Nobody has moved them.
2. Batteries charged: **3.9 V or more** at rest for a demo. The scripts refuse under 3.7 V.
3. Props: not bent, turning freely. Motors sound the same.
4. Crazyradio in the laptop, cfclient closed (only one program can use the radio).
5. Drones flat on their marks, noses to +y.
6. `python hardware/swarm_check.py`. Every drone must show the deck, at least 2 stations and a position close to its mark.
7. Everybody out of the flying area. Nobody walks between a station and the drones.

## 6.4 Stop

| | |
|---|---|
| **Ctrl+C** | all drones land |
| **Ctrl+C twice** | all motors off at once, the drones fall |

The scripts also land everything by themselves if a drone leaves the area, jumps, drops 20 cm, stops sending for 0.8 s, or if two
drones are within 20 cm.

## 6.5 Programs

| Script | What it does | Flies? |
|---|---|---|
| `swarm_check.py` | battery, stations and position of all drones | no |
| `lh_check.py` | live position of one drone | no |
| `gamepad_fly.py` | fly by hand with a PS5 controller | yes |
| `swarm_fly.py` | all drones: up, right, left, back, down | yes |
| `team_fly.py` | flies a plan file, for example the simple rule | yes |
| **`live_fly.py`** | **MARLAS decides during the flight** | yes |
| `level1_fly.py`, `level2_fly.py`, `level3_fly.py` | levels 1 to 3 | yes, but not tried yet |
| `team_report.py` | scores a flight | no |
| `set_address.py` | gives a new drone its address | no |
| `lh_calibrate.py`, `lh_copy_geometry.py` | calibration | no |

All flight scripts have `--dry-run`: the whole flight in simulation, no radio. Do that first.

## 6.6 Calibrate again (after a station was moved)

1. Mark 9 points on the floor with a tape: 3 x 3, 0.5 m apart, the middle one is (0, 0).
2. `python hardware/lh_calibrate.py calibrate --uri radio://0/80/2M/E7E7E7E701` and follow the text. Nose always to +y.
3. `python hardware/lh_calibrate.py verify` on a few points. Errors should be about 1 to 3 cm.
4. `python hardware/lh_copy_geometry.py` copies it from cf1 to the other drones.

`lh_geometry_1bs.py` is an old tool with other axes. It is only here because the calibration uses two of its functions.

## 6.7 Known problems

**A drone can lose lift and fall. The cause is not known.** cf1 and cf3 fell several times in November from about 1 m, cf2
once, also with full batteries. The battery voltage goes *up* when it happens, so the motors stop pulling. cf1 draws the
most current. Before the next flights: change the motors and props of cf1 and cf3 and test them alone with
`swarm_check.py --prop-test`. Fly low, over a soft floor, and keep people away.

**A station straight in front of the nose is received badly**, on and off. At its side it is fine. With the noses to +y this is
station 1. So check that every drone hears two stations on its own mark. Switching the drone off and on helps for a while.

**Other**

| Problem | Try |
|---|---|
| No connection | cfclient closed? radio straight in the laptop? drone off and on |
| "no Lighthouse deck" | deck pushed in? drone off and on |
| "position estimate not stable" | put it flat on its mark, 2 stations visible, off and on |
| Position is wrong by 10 cm or more | a station was moved: calibrate again |
| "heading ... must point along +y" | turn the nose to the front station |
