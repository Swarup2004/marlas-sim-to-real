# 7. Results

Everything here can be produced again with `2_check_everything.command`. The raw tables are in [`results/`](../results).

## 7.1 Real flights, 10 November 2026

3 drones, 5 moves, 1 m height, 3 maps. Value = share of the whole map in the cells that were really visited.

| Map | Method | Value | Cells | Error at the cells, mean / worst | Closest pair |
|---|---|---|---|---|---|
| A | **live MARLAS** | **91.7%** | 17 | 2.0 / 3.6 cm | 90 cm |
| A | simple rule | 91.0% | 13 | 1.7 / 2.9 cm | 45 cm |
| B | **live MARLAS** | **88.6%** | 17 | 2.3 / 3.7 cm | 86 cm |
| B | simple rule | 82.3% | 15 | 2.1 / 3.1 cm | 46 cm |
| C | **live MARLAS** | **81.0%** | 17 | 2.2 / 3.1 cm | 90 cm |
| C | simple rule | 79.6% | 14 | 2.2 / 4.2 cm | 46 cm |
| Mean | live MARLAS / simple rule | 87.1% / 84.3% | | | |

![Map B from above](figures/topview_mapB.png)

- All drones reached all their cells, 18 of 18 in every flight.
- The flights did exactly what the simulation said. So the difference between the methods is the planning, not the flying.
- **3 maps with one flight each is a demonstration, not a proof.**
- A first simple-rule flight on map A stopped because cf1 fell. It was flown again and the second one is in the table. The logs of the
  first are in `flights/` too (`193344`, `193345`).
- Positions are what the drones measured themselves with Lighthouse. There was no second system to check them.
- Maps A, B and C were each seen once in training, see below.

Simple rule: every drone goes to the neighbour cell with the highest value, with the same 0.45 m distance rule.

## 7.2 Grid policy in simulation

2000 new maps, value as a share of the best possible (the 18 best cells):

| | If a drone has no safe move: try another order (as in flight) | the run ends |
|---|---|---|
| MARLAS | 93.1% ± 0.3 | 93.1% ± 0.3 |
| Simple rule | 91.8% ± 0.2 | 83.2% ± 0.8 |
| Difference | **+1.4 ± 0.3** | +9.9 ± 0.8 |
| Random moves | | 50.5% ± 0.4 |

(± = 95% confidence interval)

**The left column is the fair one.** Most of the big difference on the right comes from the simple rule running into dead ends. With
the fix it is close to MARLAS on this small map.

**Correction.** Earlier tables used the 200 maps 20000 to 20199 (93.4% against 91.0%, difference +2.5 ± 1.0). I called these maps
"never used in training". That was wrong: the training counted its maps up from 0 and passed each of them once. The new
maps start at 500000. The policy scores almost the same there, so it did not learn the maps by heart.

**Trained again.** I ran the same training a second time on 23 December. The numbers are not identical in every digit (another
version of the packages adds up in another order), but the policy is as good: 93.7% instead of 93.4% on the validation maps, 92.8 ± 0.3% on the 2000 new
maps and +1.0 ± 0.3 against the simple rule.

## 7.3 Paper setup, 30 x 30, 5 robots, 200 steps

| 40 trials on the training map | Discounted reward | Coverage |
|---|---|---|
| MARLAS | 4.01 ± 0.16 | 0.921 |
| Greedy, same knowledge as MARLAS | 3.85 ± 0.23 | 0.928 |
| Greedy that sees everything | 4.39 ± 0.19 | 0.979 |
| Random | 0.98 ± 0.14 | 0.427 |

Clearly better than random. **Not** clearly better than a greedy robot with the same knowledge (+0.16 ± 0.18). So I could not show the
advantage from the paper. Possible reasons: only one training map, one seed and 500 updates, and the settings I had to guess.

## 7.4 Level 1 (simulation only)

200 test maps, share of the whole map, random drone behaviour:

| | 15 s | 10 s | Maps with a pass under 0.35 m (15 s) |
|---|---|---|---|
| Run 6 | **98.2%** | 88.3% | 1 |
| Run 7 | 97.0% | **89.2%** | 0 |
| Hand-made rule | 96.7% | 87.9% | 10 |
| MARLAS grid plan | 89.2% | 77.8% | 0 |
| Simple rule grid plan | 78.0% | 74.1% | 17 |

(The hand-made rule here also pushes drones apart. The one that run 7 copied does not.)

The grid plans have only 5 moves and stop in every cell, so this is not a race with equal rules. How close the
drones get, on 2000 maps: [03_keeping_apart.md](03_keeping_apart.md).

![Training of run 6 and run 7](figures/level1_training.png)

Earlier runs, same test:

| Run | What was new | 15 s | 10 s | Close |
|---|---|---|---|---|
| 1 | action = velocity, 1500 updates | 90.5% | 81.4% | 0 |
| 2 | run 1 trained longer | 92.4% | 82.7% | 0 |
| 3 | map seen from the drone, random starts, shared critic | 70.4% | 67.1% | 2 |
| 4 | run 3 + warm start | 89.0% | 79.4% | 5 |
| 5 | run 2 trained further | 92.5% | 82.4% | 0 |
| **6** | **action = target point** | 98.2% | 88.3% | 1 |
| **7** | **target point + warm start** | 97.0% | 89.2% | 0 |

The big step was the action: a point in the room instead of a velocity.

## 7.5 Level 2 (simulation only)

Share of drones that crash in 10 s / mean distance to the moving target point:

| | Random targets | Hover | Square |
|---|---|---|---|
| Learned, run 4 | 0.0% / 8.7 cm | 0.0% / 3.5 cm | 0.0% / 4.1 cm |
| Hand-tuned PID (in the simulator) | 0.5% / 12.1 cm | 0.0% / 5.8 cm | 0.0% / 5.8 cm |

## 7.6 Level 3 (simulation only)

| | Random targets | Smooth targets | Hover | Square |
|---|---|---|---|---|
| Learned, run 14 | 14.1% / 3.9 cm | 1.7% / 3.8 cm | 0.4% / 1.9 cm | 0.2% / 2.0 cm |
| Hand-made controller | 31.1% / 9.5 cm | 29.2% / 9.3 cm | 22.9% / 7.5 cm | 22.5% / 6.0 cm |

"Crash" means outside the limits where the real drone would go back to its PID. The random targets jump, the real flight script moves
smoothly. The hand-made controller expects an average drone and has not been tuned for the difficult ones, so it is a weak opponent.

**Weak point: late positions.** With 40 ms delay 84% of the drones leave the limits, even with smooth targets. The delay on the real drone
has not been measured. Measure it before flying level 3.

## 7.7 What is not shown

- Levels 1, 2 and 3 have never flown.
- The drones do not measure anything. The value map is made up.
- One seed per policy. Another seed can be better or worse.
- The random ranges in the simulators are guesses, not measurements.

## 7.8 What I would do next

1. Repair cf1 and cf3 (props, motors) and fly level 1 with the shield.
2. Replace the shield with a real CBF filter and measure the closest distance again.
3. Train level 1 with the episode ending at 0.35 m and compare with run 7. About 1 hour.
4. Measure delay, thrust and lag of the real drones and put the numbers into the simulators.
5. Then level 2: signs, hover, square. Then level 3 in the same order.
6. More flights per map, and a real sensor instead of the made-up map.
