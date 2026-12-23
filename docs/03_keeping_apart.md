# 3. How do the drones stay away from each other?

Short answer: **the policy learns it from a penalty, it is not guaranteed.** So in flight there are hard rules after the policy.

## 3.1 What each policy has

| | In training | Hard rule after the policy (in flight) |
|---|---|---|
| Grid policy (flown) | moves that bring two drones under 0.45 m are masked out | same mask + all land at 20 cm |
| Level 1, run 6 | penalty under 0.35 m | shield at 0.40 m + all land at 20 cm |
| Level 1, run 7 | **the same** penalty under 0.35 m | the same |

## 3.2 Grid policy: a mask

The drones choose one after another. Before a drone chooses, every move that would pass closer than 0.45 m to a drone
that already chose gets probability 0. The rule is the same in training and in flight, so for the planned paths this
**is** a guarantee. If a drone has no move left, the flight script tries another order.
Code: `allowed_moves` in [`marlas/arena.py`](../marlas/arena.py).

In the real flights the closest pair was 86 to 90 cm with MARLAS and 45 to 46 cm with the simple rule.

## 3.3 Runs 6 and 7: a penalty in the reward

Each drone sees where the other two are (4 of its 34 inputs). Being closer than 0.35 m to another drone costs 0.05 per
0.05 s, for both drones:

```math
r^i = \text{share of the map just collected} - 0.05 \cdot \#\{j \ne i : |x^i - x^j| < 0.35\}
```

A close pair costs the team $2 \times 0.05 / 0.05\text{ s} = 2$ points per second. The whole map is worth less than 1 point.
So half a second too close already costs more than everything there is to collect. It is about as bad as a crash,
but the episode does **not** stop there. The policy is not told how to keep apart. It finds out that paths with distance score better.

There is one more rule: a checkpoint is only saved if at most 5% of the validation maps had a pass under 0.35 m.

### What is different between run 6 and run 7?

**Not the penalty.** Both use exactly the same reward (compare `min_gap` and `gap_penalty` in
[`policies/level1_run6/config.json`](../policies/level1_run6/config.json) and
[`policies/level1_run7/config.json`](../policies/level1_run7/config.json)). The differences are:

1. the random seed (6 and 7),
2. run 7 first copies a hand-made rule for 150 batches, run 6 starts from nothing.

The hand-made rule sends each drone to the best nearby cell and does not care about distance. So run 7 starts
with a very bad habit, and the log shows PPO removing it:

| Run 7, update | Score (validation) | Maps with a pass under 0.35 m |
|---|---|---|
| after the warm start | 87.9% | 100% |
| 20 | 75.4% | 45% |
| 40 | 63.9% | 12% |
| 100 | 65.6% | 3% |
| 200 | 87.1% | 0% |
| 1020 | 96.9% | 0% |

First the policy gives up score to get apart, then it learns to collect while staying apart.

### How well does it work?

2000 new maps, 15 s, simulation with random drone behaviour (`python -m level1.spacing_test`):

| | Value | Maps with a pass under 35 cm | under 20 cm | Closest |
|---|---|---|---|---|
| Hand-made rule | 97.2% | 1613 | 1095 | 0.1 cm |
| Run 6 | 98.3% | 4 | 4 | 0.4 cm |
| Run 7 | 96.9% | 2 | 0 | 28.4 cm |

The penalty clearly works: from 1613 maps to 4 and 2. But it is not zero, and in run 6 two drones would have hit each
other. 4 against 2 out of 2000 is too few to say that one run is safer than the other.

I chose run 7 for the flight script because it had no pass under 35 cm on the 200 test maps. Run 6 had one (7 cm).

## 3.4 Can a CBF be used with an RL policy?

**Yes.** A control barrier function (CBF) filter does not have to know where a command comes from. It sits between the
policy and the drone and changes the command as little as possible, so that the distance stays large enough.
With $h = |x^i - x^j|^2 - d^2$ (positive = far enough) it asks for

```math
\dot h \ge -\alpha h
```

and picks the velocity closest to what the policy wanted that satisfies this. None of the policies here was trained with one.

What this repo has is simpler ([`level1/shield.py`](../level1/shield.py)): inside 0.40 m, the part of each velocity
that points at the other drone is removed. With the same 2000 maps:

| | Value | under 35 cm | under 20 cm | Closest |
|---|---|---|---|---|
| Hand-made rule + shield | 97.0% | 1410 | 37 | 9.0 cm |
| Run 6 + shield | 98.3% | 2 | 0 | 29.7 cm |
| Run 7 + shield | 96.9% | 3 | 0 | 32.3 cm |

So it takes away the really close passes and costs almost nothing. It still lets drones a little under 0.40 m, because
they need time to brake and the positions arrive late. A real CBF filter would start braking earlier. That is
the next thing I would try.

## 3.5 Why does the episode not end at 0.35 m?

Ending the episode like a crash would be another way to train this. We did not use it, because what we have now already does the job:
with the penalty, run 7 had a pass under 0.35 m on only 2 of 2000 maps and none under 0.20 m, and it still collects 97% of the map.
In flight the shield and the landing at 20 cm come on top. We did not train the other version, so this is not a comparison
of the two.
