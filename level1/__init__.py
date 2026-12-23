"""Level 1 sim to real: drones choose continuous velocities instead of grid squares.

Same arena, value maps, starts and score as the MARLAS grid work (5 x 5 cells of 0.5 m,
3 drones at (-1, 0), (0, 0), (+1, 0), value maps from hot_map). The policy outputs a
velocity for each drone every DECIDE_S seconds; the simulator adds the things a real
Crazyflie adds (lag, drift, position noise, delay), randomised per episode.
"""
