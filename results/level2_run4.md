# Level 2 results (simulation, randomised drones)

Crash share / mean tracking error of the moving target point.

| Controller | random | random_no_randomisation | hover | square | level1 |
|---|---|---|---|---|---|
| Hand-tuned PID | 0.5% / 12.1 cm | 0.0% / 8.1 cm | 0.0% / 5.8 cm | 0.0% / 5.8 cm | 0.0% / 6.9 cm |
| Learned (policies/level2_run4) | 0.0% / 8.7 cm | 0.0% / 6.0 cm | 0.0% / 3.5 cm | 0.0% / 4.1 cm | 0.0% / 5.7 cm |

## Stress: one setting at the edge of the training range or past it

| Controller | hover=0.8 | hover=0.55 | act_delay=3 | att_tau=0.12 | motor_tau=0.06 | wind=0.15 | vel_noise=0.05 | tilt_bias=0.03 | hover=0.85 | act_delay=5 | att_tau=0.18 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hand-tuned PID | 0.1% / 12.8 cm | 0.3% / 14.1 cm | 0.4% / 12.2 cm | 0.8% / 13.3 cm | 0.8% / 12.0 cm | 0.7% / 12.0 cm | 0.5% / 12.0 cm | 0.7% / 12.5 cm | 8.1% / 15.0 cm | 1.1% / 13.9 cm | 3.9% / 15.6 cm |
| Learned (policies/level2_run4) | 0.1% / 8.3 cm | 0.4% / 10.4 cm | 0.0% / 8.4 cm | 0.6% / 9.4 cm | 0.3% / 8.8 cm | 0.3% / 8.6 cm | 0.3% / 8.6 cm | 0.2% / 8.7 cm | 0.0% / 9.3 cm | 1.1% / 10.9 cm | 1.8% / 10.9 cm |

Training ranges: hover 0.55-0.85, curve 1.0-1.5, motor_tau 0.015-0.06, att_tau 0.03-0.12, att_gain 0.85-1.15, tilt_bias -0.03-0.03, drag 0.0-0.3, wind 0.0-0.15, gust 0.0-0.3, sag 0.0-0.05, act_delay 0-5, obs_delay 0-3, pos_noise 0.0-0.01, vel_noise 0.0-0.05, tilt_noise 0.0-0.02.
