# 4. From simulation to the real drones

The idea: start with a policy that only makes big decisions and let the normal drone controller do the rest. Then
give the network more of the work, level by level.

```mermaid
flowchart LR
  subgraph Grid
  g[network: next cell] --> gp[position control] --> ga[attitude control] --> gm[motors]
  end
```
```mermaid
flowchart LR
  subgraph Level 1
  a[network: target point] --> v[velocity] --> ap[velocity control] --> aa[attitude control] --> am[motors]
  end
```
```mermaid
flowchart LR
  subgraph Level 2
  b[network: tilt and thrust] --> ba[attitude control] --> bm[motors]
  end
```
```mermaid
flowchart LR
  subgraph Level 3
  c[network: motor forces] --> cm[motors]
  end
```

## Grid (flown)

[`hardware/live_fly.py`](../hardware/live_fly.py) runs on the laptop. At every step it

1. reads where the three drones really are,
2. rounds that to cells,
3. lets the policy choose the next cells, with the same 0.45 m mask as in training,
4. sends `go_to` to the drones and waits until all have arrived.

If a drone drifted into another cell, the plan goes on from the real cell. On 10 November that was never needed.

Why it worked straight from simulation: the network only decides *where to go*, and the drones got there with 2 cm
error on average. For the network the real room looks almost the same as the simulation.

## Level 1 (simulation only)

[`hardware/level1_fly.py`](../hardware/level1_fly.py): every 0.5 s the policy gives a target point per drone. The laptop turns
it into a velocity and sends it 10 times per second. The shield from [03_keeping_apart.md](03_keeping_apart.md) is always on.

## Level 2 (simulation only)

[`hardware/level2_fly.py`](../hardware/level2_fly.py): the network runs on the laptop 50 times per second and sends roll, pitch and
thrust over the radio. The delay of the radio is the main problem. That is why delays up to 100 ms are in the training
and the policy sees its last 5 commands.

Before the first flight run `--check-signs`. Motors off, tilt the drone by hand, and the script checks that every sign
is right. A wrong sign means a crash in the first second.

## Level 3 (simulation only)

100 decisions per second over the radio is not possible, so the network runs on the drone, in C
([`l3_controller.c`](../firmware/level3/app/src/l3_controller.c)). It needs its own firmware, see [05_firmware.md](05_firmware.md).

The normal controller always runs next to it and the drone starts and lands with it. The network only gets the motors
when the parameter `l3.on` is set to 1. The drone switches back **by itself** if it is 30 cm from the target, tilts over
35°, spins over 20 rad/s or the network gives something that is not a number.

First flights, in this order: `--check` (motors off), hover, then square. Weak point: in simulation it fails when the position is 40 ms
late or more. How late it really is has not been measured.
