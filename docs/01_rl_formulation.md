# 1. The problem as reinforcement learning

Three drones have a few seconds to collect as much value as possible from a map. The value stands for "how
interesting is it to measure here". Each place only counts once, so the drones should split up, go for the good
places and not get close to each other.

The value map is made on the computer. The drones have no real sensor for it.

There are four policies in this repo. They solve the problem with less and less help from the drone's own controller:

| | Policy decides | How often | Who turns that into motor commands | Flown? |
|---|---|---|---|---|
| **Grid** (MARLAS) | which of the 8 neighbouring cells | once per move | drone firmware (position control) | **yes, 10 Nov 2026** |
| **Level 1** | a target point in the room | every 0.5 s | laptop makes a velocity, firmware does the rest | no, simulation only |
| **Level 2** | tilt and thrust | 50 times per second | firmware (attitude control) | no, simulation only |
| **Level 3** | force of each of the 4 motors | 100 times per second | nobody, straight to the motors | no, simulation only |

The first two solve the search task with 3 drones. Levels 2 and 3 only fly one drone along a moving target point.
That is the part of the firmware they replace.

## 1.1 Grid policy (MARLAS)

This is my version of MARLAS [(Pan, Manjanna, Hsieh, 2022)](https://arxiv.org/abs/2207.07751), written from the paper.
There was no public code, so everything the paper leaves open is listed in one place: `ASSUMPTIONS` in
[`marlas/__init__.py`](../marlas/__init__.py).

It is a decentralised problem: every drone has its own observation and chooses its own move, but all of them use the
**same network** and are trained for the **team's** reward.

**State.** The value map $F$, the drone positions $x^1, x^2, x^3$ and which cells are already used.

**What drone $i$ knows.** It does not see everything. It keeps

- its own reward map $F_i$ (cells it knows are used are set to a small negative value),
- a belief map $b_{ij}$ for every teammate $j$: the probability that $j$ is in each cell,
- its own last positions.

Between meetings the teammate is assumed to walk randomly to one of the 8 neighbours. When the teammate is in range,
the belief jumps to its real cell and both share their recent paths. Places where a teammate probably is become
less valuable:

```math
F_i \leftarrow F_i \cdot \mathrm{clip}\Big(1 - \sum_{j \ne i} b_{ij},\ 0,\ 1\Big)
```

**Observation: 110 numbers.** Four maps (reward, teammates, own history, "is on the map") are looked at around the
drone at three sizes: blocks of 1, 3 and 9 cells, 3 x 3 blocks each. So near cells are seen exactly and far ones as
averages. That is $4 \times 3 \times 9 = 108$, plus the drone's row and column. Code: [`features.py`](../marlas/features.py).

**Action.** One of the 8 neighbouring cells.

**Reward.** The value of the cell it enters. Two drones entering the same cell share the value and pay a penalty:

```math
r^i_t = \frac{F(x^i_{t+1})}{c} - 2\,[c > 1], \qquad c = \text{drones in that cell}
```

**Goal.** Maximise the expected discounted team reward, with $\gamma = 0.9$:

```math
J(\theta) = \mathbb{E}\Big[\sum_{t=0}^{H-1} \gamma^t\ \tfrac{1}{N}\sum_{i=1}^{N} r^i_t\Big]
```

**Network.** 110 → 128 → 128 → 8, tanh, softmax at the end.

There are two sizes of the problem:

| | Paper setup | The one that flew |
|---|---|---|
| Map | 30 x 30, one map | 5 x 5 cells of 0.5 m, **new random map every episode** |
| Drones | 5 | 3 |
| Moves | 200 | 5 |
| Start | random | (-1, 0), (0, 0), (+1, 0) m |
| Too close | penalty and a push away, as in the paper | **moves under 0.45 m are not allowed** (masked) |
| Files | `marlas/env.py`, `train.py` | `marlas/arena.py`, `train_arena.py` |

The mask is explained in [03_keeping_apart.md](03_keeping_apart.md).

## 1.2 Level 1: target points instead of cells

No grid any more. The drones move freely over the same 2.5 x 2.5 m map. Code: [`level1/world.py`](../level1/world.py).

**Observation: 34 numbers per drone.** Own position (2), own velocity (2), time left (1), where the two other drones
are relative to it (4), value left in each of the 25 cells (25).

**Action.** A point $g^i$ in the room, every 0.5 s. The drone flies towards it with

```math
v = 2\,(g - x), \qquad |v| \le 0.3 \text{ m/s}
```

The policy may change the point before the drone gets there.

**Reward** for drone $i$ in each 0.05 s simulation step:

```math
r^i = \frac{\text{value it just collected}}{\text{value of the whole map}} \;-\; 0.05 \cdot \#\{\,j \ne i : |x^i - x^j| < 0.35 \text{ m}\,\}
```

All three drones are trained on the sum over the team. A flight is 15 s, so 30 decisions. $\gamma = 0.99$.

**Network.** 34 → 128 → 128 → 2, tanh. A second network of the same size estimates the value. It is only used in training.

## 1.3 Level 2: tilt and thrust

One drone has to stay on a point that moves through the room. Code: [`level2/sim.py`](../level2/sim.py).

**Observation: 29 numbers.** Position error (3), velocity (3), velocity of the target point (3), tilt (2), integral of
the error (3), its own last 5 commands (15). The last commands are there because the radio is late: the policy can
see what it already asked for but does not feel yet.

**Action.** Tilt towards x, tilt towards y (at most 15°) and thrust. 50 times per second.

**Reward per step**, with $d$ the distance to the target point:

```math
r = e^{-d/0.1} - 0.1\,|v - v_{target}| - 0.05\,|a_t - a_{t-1}| - 0.05\,|tilt| / 15°
```

and $-10$ for a crash, which ends the episode. A crash here is: touching the floor, more than 0.6 m from the target,
tilt over 0.7 rad, or leaving the area.

**Network.** 29 → 64 → 64 → 3.

## 1.4 Level 3: motor forces

Same task, but nothing of the normal controller is left. Code: [`level3/sim.py`](../level3/sim.py).

**Observation: 40 numbers.** Position error (3), rotation matrix (9), velocity (3), target velocity (3), turning
rates (3), integral of the error (3), last 4 commands (16).

**Action.** Four motor forces. 100 times per second.

**Reward.** As level 2, with extra terms for spinning, a wrong heading and, from 20° on, for tilting:

```math
r = e^{-d/0.1} - 0.1\,|v - v_{target}| - 0.02\,|\omega| - 0.2\,(1 - \cos\psi) - 0.05\,|a_t - a_{t-1}| - \frac{\max(0,\ tilt - 20°)}{15°}
```

($\cos\psi$ is the entry of the rotation matrix that is 1 when the nose points the right way.)
A crash gives $-10$. The limits are the ones where the real drone would switch back to its normal controller:
30 cm from the target, 35° tilt or 20 rad/s. So the policy learns to stay inside them.

**Network.** 40 → 64 → 64 → 4, small enough for the processor on the drone.

Next: [how they are trained](02_training_pipeline.md).
