# 8. Where is what?

```
marlas/      grid policy
  env.py             the paper's sampling problem: moves, rewards, used cells
  beliefs.py         what each robot knows about the others and the map
  features.py        the 110 inputs of the network
  policy.py          the network and the paper's collision rules
  train.py           REINFORCE, paper setup 30 x 30           -> evaluate.py, run_baselines.py
  arena.py           our 5 x 5 version with 3 drones and the 0.45 m mask
  train_arena.py     training of the policy that flew         -> evaluate_arena.py
  field.py           random value maps
  export_plan.py     writes a fixed plan file for team_fly.py

level1/      target points
  world.py           simulator and reward
  train.py           PPO and warm start (runs 6 and 7)
  shield.py          safety filter for the flight
  evaluate.py        table against the other methods
  spacing_test.py    how close do the drones get, 2000 maps
  baselines.py       hand-made rule and grid plans
  export.py          weights for the flight script

level2/      tilt and thrust
  sim.py             drone simulator, reward, hand-made PID
  train.py           PPO, also used for level 3
  evaluate.py, export.py

level3/      motor forces
  sim.py             drone simulator with 4 motors, reward, hand-made controller
  onboard.py         Python copy of the C code
  evaluate.py, export.py

hardware/    everything that talks to the drones, see docs/06_hardware.md
firmware/    binaries, patch, C code of level 3, build script
policies/    trained networks with config and training log
plans/       fixed flight plans and maps
flights/     logs of the real flights (position, wanted position, motors)
results/     result tables
tests/       unit tests, they also score the real flights again
scripts/     check everything, check the firmware, draw the figures
paper/       the paper (PDF and its source)
runs/        your own new results, not in git
```

## Where do I change ...?

| | |
|---|---|
| the distance penalty of level 1 | `min_gap` and `gap_penalty` in `level1/world.py` |
| the distance rule of the grid policy | `allowed_moves` in `marlas/arena.py` |
| the shield | `SHIELD_M` in `level1/shield.py` |
| the reward | `step` in the simulator of each level |
| the random ranges | `RAND` in the simulator of each level |
| network size | `mlp` / `Net` in `train.py`, `hidden` in `marlas/__init__.py` |
| a new value map | `hot_map` in `marlas/field.py`, or write your own `field` into a plan file |
| list of drones | `hardware/drones.py` |
| battery and safety limits in flight | top of `hardware/team_fly.py` |
