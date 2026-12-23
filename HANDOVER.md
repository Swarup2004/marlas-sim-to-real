# Handover

How to take over this project, step by step. You need a Mac (or Linux) and, for flying, the lab.

## 1. Get it running (15 minutes, no drone)

1. Download: green button **Code → Download ZIP** and unpack it, or
   ```bash
   git clone https://github.com/Swarup2004/marlas-sim-to-real.git
   ```
2. You need Python 3.11, 3.12 or 3.13 from [python.org](https://www.python.org/downloads/).
3. Double-click these files in order:

| File | What it does | Drone? |
|---|---|---|
| `1_setup.command` | installs everything into the folder `.venv`. Once | no |
| `2_check_everything.command` | tests, all policies in simulation, real flight logs, dry runs, firmware files. 2 to 3 minutes | no |
| `3_train.command` | trains a policy again. Choose `quick` for a 1 minute try | no |
| `4_flash_firmware.command` | writes firmware to a drone. Asks first | **yes** |
| `5_fly_demo.command` | check the drones, then fly a demo. Asks first | **yes** |

If the Mac says the file cannot be opened: right-click it → **Open** → **Open**. Or use the terminal: `bash 1_setup.command`.
On Linux always use the terminal.

At the end of step 2 it must say **ALL CHECKS PASSED**. The report is in `runs/check/REPORT.md`. This does not check the real drones.

## 2. What is ready and what is not

| | Simulation | Real drones |
|---|---|---|
| Grid policy (MARLAS), 3 drones | done | **flown on 10 November 2026**, 3 maps |
| Level 1, target points, 3 drones | done | script ready, **not flown** |
| Level 2, tilt and thrust, 1 drone | done | script ready, **not flown** |
| Level 3, motor forces on the drone, 1 drone | done | firmware ready, **not flown** |

## 3. Fly the demo that worked

Read [docs/06_hardware.md](docs/06_hardware.md) first, all of it. Then:

1. Stations on, batteries 3.9 V or more, radio straight in the laptop, cfclient closed.
2. cf1 on (-1, 0), cf2 on (0, 0), cf3 on (+1, 0), noses to the front station (+y). Everybody out of the area.
3. `5_fly_demo.command` → `check`. All three must be ready.
4. → `hover`. Three drones hover at 0.5 m and land.
5. → `marlas`. The policy chooses the cells during the flight, about half a minute.
6. Score it with the date and time that the script prints:
   ```bash
   .venv/bin/python hardware/team_report.py 2026-11-10_190532
   ```

**Ctrl+C lands all drones. Ctrl+C twice cuts the motors.**

Known problem: cf1 and cf3 sometimes lose lift and fall, cause unknown. Check motors and props before flying.

## 4. Firmware

The latest firmware on the drones is **`firmware/cf2_led_quiet_2025.02.bin`**: Bitcraze release 2025.02, where the lights only come on when they mean
something (charging, full, low battery, error). The PID gains in it are the normal ones from Bitcraze. All values, how to change them and how
to build the firmware: [docs/05_firmware.md](docs/05_firmware.md) and [firmware/README.md](firmware/README.md).

The drones already have it. You only need to flash a new drone, or to go back.

## 5. Try the next levels on a real drone

One at a time, low, with one drone (level 1 needs three). Do the dry run first, stop at the first thing that looks wrong.

1. **Level 1**
   ```bash
   .venv/bin/python hardware/level1_fly.py --map A --dry-run
   ```
   Then `5_fly_demo.command` → `level1`. It uses cf2, cf3, cf4 unless you say `--assign`.
2. **Level 2**: `level2signs` (motors off, tilt by hand, every line must be right), then `level2` (hover). After that `--mode square`.
3. **Level 3**: flash firmware 3, then
   ```bash
   .venv/bin/python hardware/level3_fly.py --check --drone cf2
   ```
   then `level3` (hover), then `--mode square`. Put firmware 1 back afterwards.

## 6. Read about it

| | |
|---|---|
| [1. RL formulation](docs/01_rl_formulation.md) | state, observation, action, reward of all four policies |
| [2. Training pipeline](docs/02_training_pipeline.md) | algorithms, settings, data, random drones, export |
| [3. Keeping apart](docs/03_keeping_apart.md) | how runs 6 and 7 avoid the other drones, and CBF |
| [4. Sim to real](docs/04_sim_to_real_levels.md) | the levels, what runs where |
| [5. Firmware](docs/05_firmware.md) | lights, PID gains, level 3 on the drone |
| [6. Hardware](docs/06_hardware.md) | setup, checklist, calibration, known problems |
| [7. Results](docs/07_results.md) | all numbers, limits, next steps |
| [8. Code map](docs/08_code_map.md) | which file does what, where to change things |
| [Paper](paper/paper.pdf) | everything in short |
