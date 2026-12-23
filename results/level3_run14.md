# Level 3 results (motor level simulation, randomised drones)

Crash share / mean tracking error of the moving target point. Leaving the limits where the drone hands back to its PID counts as a crash.

| Controller | random | random_no_randomisation | smooth | hover | square |
|---|---|---|---|---|---|
| Geometric controller | 31.1% / 9.5 cm | 0.0% / 7.1 cm | 29.2% / 9.3 cm | 22.9% / 7.5 cm | 22.5% / 6.0 cm |
| Learned (policies/level3_run14) | 14.1% / 3.9 cm | 0.0% / 3.8 cm | 1.7% / 3.8 cm | 0.4% / 1.9 cm | 0.2% / 2.0 cm |

## Stress, random goals

| Controller | mass=0.04 | gain=0.75 | motor_tau=0.05 | act_delay=1 | obs_delay=2 | com=0.002 | wind=0.15 | gyro_bias=0.02 | act_delay=2 | obs_delay=4 | gain=0.7 | motor_tau=0.07 | act_delay=3 | obs_delay=6 | com=0.004 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Geometric controller | 57.8% / 10.3 cm | 78.2% / 11.5 cm | 48.0% / 10.0 cm | 40.8% / 10.0 cm | 32.9% / 9.8 cm | 57.0% / 10.8 cm | 34.2% / 9.9 cm | 33.6% / 9.9 cm | 93.4% / 11.8 cm | 32.3% / 9.8 cm | 91.2% / 12.3 cm | 62.7% / 9.8 cm | 100.0% / 900.0 cm | 34.2% / 9.9 cm | 82.2% / 11.6 cm |
| Learned (policies/level3_run14) | 4.2% / 5.0 cm | 8.2% / 5.5 cm | 9.0% / 4.5 cm | 4.5% / 4.5 cm | 8.4% / 4.8 cm | 6.2% / 4.8 cm | 3.3% / 4.6 cm | 3.3% / 4.6 cm | 20.5% / 4.5 cm | 90.9% / 5.9 cm | 22.5% / 6.0 cm | 27.6% / 4.4 cm | 86.3% / 4.6 cm | 100.0% / 900.0 cm | 18.8% / 5.4 cm |

## Stress, smooth target

| Controller | act_delay=1 | act_delay=2 | act_delay=3 | obs_delay=2 | obs_delay=4 | obs_delay=6 | motor_tau=0.07 | gain=0.7 | com=0.004 |
|---|---|---|---|---|---|---|---|---|---|
| Geometric controller | 39.5% / 9.6 cm | 93.8% / 11.0 cm | 99.9% / 13.2 cm | 31.8% / 9.4 cm | 31.3% / 9.4 cm | 32.4% / 9.4 cm | 61.1% / 9.4 cm | 89.2% / 11.8 cm | 79.1% / 11.4 cm |
| Learned (policies/level3_run14) | 2.1% / 4.1 cm | 7.7% / 4.1 cm | 76.4% / 4.3 cm | 2.2% / 4.3 cm | 84.2% / 5.7 cm | 100.0% / 900.0 cm | 12.5% / 4.1 cm | 14.4% / 5.7 cm | 11.6% / 5.1 cm |

Training ranges: mass 0.028-0.04, inertia 0.8-1.25, gain 0.75-1.25, motor_spread 0.0-0.06, kq 0.8-1.2, com 0.0-0.002, motor_tau 0.015-0.05, drag 0.0-0.3, wind 0.0-0.15, gust 0.0-0.3, act_delay 0-1, obs_delay 0-2, pos_noise 0.0-0.005, vel_noise 0.0-0.03, gyro_noise 0.0-0.05, gyro_bias 0.0-0.02, att_noise 0.0-0.02.
