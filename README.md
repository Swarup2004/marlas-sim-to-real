# MARLAS from simulation to real Crazyflies

Three small drones search a room together. A neural network, trained only in simulation, decides where each one flies
so that they collect as much of a value map as possible in a short time and keep away from each other.

Independent study by Swarup Patil with Prof. Sandeep Manjanna. The method follows
[MARLAS (Pan, Manjanna, Hsieh, 2022)](https://arxiv.org/abs/2207.07751), written again from the paper.

![Real flight on map B, seen from above](docs/figures/topview_mapB.png)

*Real flight tracks, 10 November 2026. Left: the network chooses the cells during the flight. Right: a simple rule.*

## Start here

**[HANDOVER.md](HANDOVER.md)**: how to run, check and fly everything, step by step.

```bash
git clone https://github.com/Swarup2004/marlas-sim-to-real.git
```
```bash
cd marlas-sim-to-real && bash 1_setup.command
```
```bash
bash 2_check_everything.command
```

On a Mac you can also double-click the `.command` files. No drone is needed for this.

## What is in it

| | The network decides | Real drones? |
|---|---|---|
| **Grid (MARLAS)** | the next cell | **flown**, 3 drones, 3 maps |
| **Level 1** | a target point, every 0.5 s | simulation only |
| **Level 2** | tilt and thrust, 50 Hz | simulation only |
| **Level 3** | the force of each motor, 100 Hz, on the drone itself | simulation only |

- **[docs/](docs)**: [RL formulation](docs/01_rl_formulation.md), [training pipeline](docs/02_training_pipeline.md),
  [how the drones keep apart](docs/03_keeping_apart.md), [sim to real](docs/04_sim_to_real_levels.md), [firmware](docs/05_firmware.md),
  [hardware](docs/06_hardware.md), [results](docs/07_results.md), [code map](docs/08_code_map.md)
- **[paper/paper.pdf](paper/paper.pdf)**: the project as a short paper
- **[firmware/](firmware)**: the firmware that is on the drones, ready to flash, and its source changes

## Main results

- **Real flights:** 87.1% of the map value with the network, 84.3% with the simple rule (mean of 3 maps, one flight each). The drones reached
  their cells with about 2 cm error and never came closer than 86 cm with the network.
- **Simulation, 2000 new maps:** 93.1% against 91.8% of the best possible, so a small but clear advantage of 1.4 ± 0.3 points.
- **Level 1:** 97 to 98% of the map in 15 s in simulation.
- **Not shown:** levels 1 to 3 on real drones, and a real sensor. All limits are in [docs/07_results.md](docs/07_results.md).

## Licence

My code: [MIT](LICENSE). The folder `firmware/` is based on Bitcraze's Crazyflie firmware and is under the [GPL](firmware/LICENSE.txt).
