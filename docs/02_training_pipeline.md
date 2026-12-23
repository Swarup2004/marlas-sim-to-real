# 2. Training pipeline

```mermaid
flowchart LR
  A[random maps and<br>random drone behaviour] --> B[fly many episodes<br>in simulation]
  B --> C[advantage: was it better<br>than expected?]
  C --> D[update the network]
  D --> B
  D -->|now and then| E[validation]
  E -->|best so far| F[policy.pt]
  F --> G[test on new maps]
  F --> H[export: policy.npz<br>or C code]
  H --> I[dry run] --> J[flight]
```

Everything can be started from `3_train.command`. New runs go to `runs/`, the policies in `policies/` are never overwritten.

## 2.1 Data split

| Maps | Seeds | Used for |
|---|---|---|
| Training | grid: from 0, level 1: from 1,000,000 up | a new map every episode |
| Validation | 10000 to 10059 | choosing the checkpoint |
| Test, level 1 | 20000 to 20199 | final numbers only |
| Test, grid policy | 500000 to 501999 | final numbers only |
| Spacing test | 30000 to 31999 | how close do the drones get |

Maps A, B, C (the ones that were flown) are 20000, 20001, 20002.

**A mistake I found while writing this.** The grid training simply counts the maps up from 0, and 3000 updates of 40 maps
reach 119,999. So the validation maps and maps 20000 to 20199, with A, B and C, were each seen **once** during the grid
training. On 2000 maps that are really new the policy gets 93.1% instead of 93.4%, so it did not learn them by heart, but
"never seen" was wrong and the clean numbers are the ones to use ([07_results.md](07_results.md)). For a new training
use `--first-map 1000000`. Level 1 does not have this problem.

## 2.2 Grid policy: REINFORCE

[`marlas/train_arena.py`](../marlas/train_arena.py), 3000 updates, 5 to 15 minutes on a MacBook.

1. Play 40 episodes on 40 new maps. The moves are drawn from the network's probabilities.
2. Return of every step: $G_t = r_t + \gamma G_{t+1}$, with $r_t$ the mean reward of the three drones.
3. Advantage: $A_t = G_t - \text{mean of } G_t \text{ over the 40 episodes}$, then divided by its standard deviation.
4. Make moves with a positive advantage more likely:

```math
L = -\frac{1}{n}\sum \log \pi_\theta(a_t \mid o_t)\, A_t \;-\; \beta\,H(\pi_\theta)
```

$H$ is the entropy, it keeps the policy from settling on one move too early. Four settings are trained
($\gamma$ 0.9 or 0.99, $\beta$ 0 or 0.01). Validation picks the best one: $\gamma = 0.9$, $\beta = 0.01$, after 1400
updates, 93.4%. This is the policy that flew.

*Centralised training, decentralised execution*: the training uses the reward of the whole team, but each drone
chooses its move only from its own features.

The paper setup (30 x 30, 5 robots, 200 steps) is trained with [`marlas/train.py`](../marlas/train.py):
`python -m marlas.train --out runs/paper --updates 500`.

## 2.3 Levels 1 to 3: PPO

REINFORCE needs many episodes and throws them away after one update. Levels 1 to 3 have continuous actions and many
more decisions, so they use PPO with a second network that estimates the value $V(o)$.

Advantage (GAE):

```math
\delta_t = r_t + \gamma V(o_{t+1}) - V(o_t), \qquad A_t = \delta_t + \gamma\lambda A_{t+1}
```

Loss, with $\rho = \pi_{new}(a|o) / \pi_{old}(a|o)$:

```math
L = -\mathbb{E}\big[\min(\rho A,\ \mathrm{clip}(\rho, 0.8, 1.2)\, A)\big] + 0.5\ \mathbb{E}\big[(V - G)^2\big]
```

The clip stops the policy from changing too much in one update. The action is drawn from a normal distribution
around the network's output. The network also learns how wide that is, and in flight only the middle is used.

| | Level 1, run 6 / 7 | Level 2, run 4 | Level 3, run 14 |
|---|---|---|---|
| Updates | 4000 | 600 | 2600 in 6 runs |
| Simulated at once | 256 worlds x 3 drones | 1024 drones | 1024 drones |
| Steps per update | 30 (one flight) | 128 | 256 |
| $\gamma$, $\lambda$ | 0.99, 0.95 | 0.99, 0.95 | 0.995, 0.95 |
| Learning rate | 3e-4 | 3e-4 | 3e-4, later 1e-4 |
| Passes over the data | 5 | 5 | 5 |
| Warm start | none / 150 batches | 40 batches | 100 batches |
| Checkpoint | best score with a close pass on at most 5% of the maps | lowest error + crash share | same |

The exact settings of every run are in its `config.json`.

### Warm start

Before PPO starts, the network can copy a simple hand-made controller (minimise the squared difference of the actions).

- Level 1, run 7: copies "each drone flies to the best nearby cell". Run 6 has no warm start.
- Levels 2 and 3: copy a hand-made PID or geometric controller. From nothing, a drone only falls and learns very little.

### Domain randomisation

The simulator is not the real drone. So every episode gets a drone that behaves a little differently, and the policy
has to work for all of them. Ranges:

| Level 1 | |
|---|---|
| Lag behind the velocity command | 0.15 to 0.45 s |
| Drift | 0 to 4 cm/s |
| Velocity noise, position error | 0 to 3 cm/s, 0 to 2 cm |
| Position delay | 0 to 0.15 s |
| Real speed / asked speed | 0.85 to 1.1 |

| Level 2 | |
|---|---|
| Thrust needed to hover | 55 to 85% |
| Motor lag, attitude lag | 15 to 60 ms, 30 to 120 ms |
| Reached tilt / asked tilt | 0.85 to 1.15, plus up to 0.03 rad trim error |
| Command delay, state delay | 0 to 100 ms, 0 to 60 ms |
| Wind, gusts, battery sag, sensor noise | see `RAND` in `level2/sim.py` |

| Level 3 | |
|---|---|
| Mass | 28 to 40 g |
| Inertia, force of the motors | x 0.8 to 1.25, x 0.75 to 1.25 |
| Centre of mass, difference between motors | up to about 2 mm, 6% |
| Motor lag | 15 to 50 ms |
| Command delay, position delay | 0 to 20 ms, 0 to 30 ms (last run) |

These ranges are guesses on the safe side. They were not measured on the drones.

### How level 3 got to run 14

Each run continues from the one before.

| Run | Updates | What changed |
|---|---|---|
| 1 | 600 | warm start, first version |
| 3 | 300 | crash limits set to the real hand-back limits |
| 5 | 300 | longer delays |
| 8 | 500 | penalty for tilting over 20°, learning rate 1e-4 |
| 9 | 400 | target point accelerates smoothly (1 to 4 m/s²), like the real `go_to` |
| 14 | 500 | exploration noise turned up again, longer delays |

Configs and logs of the earlier runs are in `policies/level3_run14/history/`. The runs in between were side tries
that did not lead anywhere. The code changed between these runs (crash limits, tilt penalty), so training again from
the start gives a similar policy, not exactly this one.

## 2.4 From the network to the drone

- `policy.npz`: the weights as plain numpy arrays. The flight scripts do not need torch.
- Level 3: [`level3/export.py`](../level3/export.py) writes the weights as a C header, which is built into the firmware.
  [`level3/onboard.py`](../level3/onboard.py) is a line-by-line Python copy of the C code, used to test it.
