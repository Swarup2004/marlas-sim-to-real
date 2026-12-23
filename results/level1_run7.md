# Level 1 results (simulation, randomised drones)

Share of the map value collected on 200 unseen maps. A, B, C are the maps flown on 10 November.

## Flight time 15 s

| Method | Mean | A | B | C | Closest pair (m) | Maps with a pass under 0.35 m |
|---|---|---|---|---|---|---|
| Learned policy (level 1) | 97.0% | 97.9% | 100.0% | 99.2% | 0.40 | 0 |
| MARLAS grid plan, flown | 89.2% | 92.4% | 90.8% | 92.2% | 0.44 | 0 |
| Simple rule grid plan, flown | 78.0% | 37.1% | 61.9% | 81.6% | 0.20 | 17 |
| Hand-made: head for best nearby square | 96.7% | 95.8% | 94.6% | 97.9% | 0.33 | 10 |

## Flight time 10 s

| Method | Mean | A | B | C | Closest pair (m) | Maps with a pass under 0.35 m |
|---|---|---|---|---|---|---|
| Learned policy (level 1) | 89.2% | 95.8% | 94.5% | 88.0% | 0.43 | 0 |
| MARLAS grid plan, flown | 77.8% | 82.6% | 85.6% | 67.7% | 0.59 | 0 |
| Simple rule grid plan, flown | 74.1% | 37.1% | 61.9% | 74.5% | 0.22 | 16 |
| Hand-made: head for best nearby square | 87.9% | 92.7% | 84.0% | 92.8% | 0.33 | 6 |

The grid plans have 5 moves. A flown plan can collect more than its own cells, because the drones cross other cells on the way.
