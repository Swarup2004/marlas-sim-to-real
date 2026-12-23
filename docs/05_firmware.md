# 5. Firmware

Ready files and flashing: [`firmware/README.md`](../firmware/README.md). Here is what is inside.

## 5.1 What is on the drones now

`firmware/cf2_led_quiet_2025.02.bin`. This is Bitcraze's release 2025.02 with **one change: the lights**.
It is on cf1, cf2, cf3 (since 9 November 2026) and cf4 (since 29 November 2026).

Normally the LEDs of a Crazyflie are always doing something. In a Lighthouse room I wanted them dark, except when they
mean something:

| Light | Meaning |
|---|---|
| red blinking, front left | charging |
| blue blinking, back left | fully charged |
| low battery light | land and charge |
| red pattern after switching on | self test failed |
| crash pattern | the firmware crashed |
| **nothing** | normal, **also when the drone is on** |

Careful: a dark drone can be switched on. The Lighthouse deck and the radio have their own lights, they are not changed.

The change is in four files ([`led_quiet.patch`](../firmware/led_quiet.patch), about 30 lines): `led.c`, `ledseq.c`,
`pm_stm32f4.c` and `system.c`.

## 5.2 The PID controller

The controller of the firmware is a cascade of PIDs: position → velocity → angle → turning rate → motors.

**The gains are Bitcraze's normal values. They are not changed in this firmware.** The drones reached every cell with
about 2 cm error, so there was no need. For reference:

| Loop | P | I | D | Parameter names |
|---|---|---|---|---|
| Position x, y | 2 | 0 | 0 | `posCtlPid.xKp` ... |
| Position z | 2 | 0.5 | 0 | `posCtlPid.zKp` ... |
| Velocity x, y | 25 | 1 | 0 | `velCtlPid.vxKp` ... |
| Velocity z | 25 | 15 | 0 | `velCtlPid.vzKp` ... |
| Angle roll, pitch | 6 | 3 | 0 | `pid_attitude.roll_kp` ... |
| Angle yaw | 6 | 1 | 0.35 | `pid_attitude.yaw_kp` ... |
| Rate roll, pitch | 250 | 500 | 2.5 | `pid_rate.roll_kp` ... |
| Rate yaw | 120 | 16.7 | 0 | `pid_rate.yaw_kp` ... |

They are set in `src/platform/interface/platform_defaults_cf2.h` of the Crazyflie source. To try other gains you do not need
to flash: change the parameters in cfclient (tab *Parameters*). They go back to normal after a restart.

Where a PID **was** tuned by hand is the simulator: the hand-made controllers that levels 2 and 3 are compared with
(`PID` in `level2/sim.py` and `level3/sim.py`). They never run on a drone.

## 5.3 Level 3 firmware

`firmware/level3/cf2_level3_run14.bin` = the quiet LED firmware + the level 3 network. **It has never been flown.**

The network is an "out-of-tree controller": extra code that is compiled in, without changing Bitcraze's files. Until the
parameter `l3.on` is 1, the drone flies with the normal PID.

| | |
|---|---|
| Code | [`l3_controller.c`](../firmware/level3/app/src/l3_controller.c) |
| Weights | `policies/level3_run14/l3_weights.h`, made by `level3/export.py` |
| Size of the network | 40 → 64 → 64 → 4 |
| Runs at | 100 Hz |
| Parameters | `l3.on`, `l3.maxErr` (0.30 m), `l3.maxTilt` (35°), `l3.yawDeg` (90) |

Every tick:

1. The PID calculates its commands as always.
2. Every 10 ms, if `l3.on` is 1, the network calculates four motor forces from the state.
3. The forces are turned into thrust and torques, exactly backwards to what the firmware's mixer does next. So each
   motor gets the force that the network wanted.
4. If a limit is broken, `l3.on` goes back to 0 and the PID has the drone again in the same tick.

What was tested: a Python copy of the C code gives the same output as the trained network, and the weights are in the
binary (`scripts/check_firmware.py`). The C code itself has never controlled a drone.

## 5.4 Build it again

`bash firmware/build.sh quiet` and `bash firmware/build.sh level3`. The quiet build gives **exactly the same file**, byte for
byte, as the one on the drones, so you can be sure that the patch is all there is.
You need the Arm GNU toolchain 13.2.rel1, with another version the file will be a little different.
