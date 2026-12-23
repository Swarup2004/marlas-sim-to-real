# Firmware

| File | What it is | Flown? |
|---|---|---|
| **`cf2_led_quiet_2025.02.bin`** | **the latest one on the drones**: release 2025.02, lights only when they mean something | yes |
| `cf2_stock_2025.02.bin` | the same release without the change, to go back | |
| `level3/cf2_level3_run14.bin` | quiet LEDs + the level 3 network | **no** |
| `led_quiet.patch` | the LED change as a patch | |
| `level3/app/` | source code of the level 3 controller | |
| `build.sh` | builds both from Bitcraze's source | |

What the lights mean, the PID gains and how level 3 works: [`docs/05_firmware.md`](../docs/05_firmware.md).

## Flash

Double-click `4_flash_firmware.command` in the main folder. It checks the file, asks which drone and asks again before it writes.

Or by hand, one drone at a time (here cf2):

```bash
.venv/bin/cfloader flash firmware/cf2_led_quiet_2025.02.bin stm32-fw -w radio://0/80/2M/E7E7E7E702
```

A new drone still has the address `E7E7E7E7E7`. Give it its own number first: `python hardware/set_address.py 5`.

- Only the main processor is written. The radio address and the Lighthouse calibration stay on the drone.
- If the drone does not answer afterwards, switch it off and on. That happened once.
- If flashing was interrupted: switch the drone off, hold the button about 3 seconds until the blue lights blink, and run
  `cfloader flash <file> stm32-fw` without `-w`.
- A new Lighthouse deck can need its own update. Sign: the console says `FPGA not booted. Lighthouse disabled!` and the
  drone sees no station. Update the deck with cfclient (*Connect → Bootloader*).

## Check

`python scripts/check_firmware.py` compares the files with these checksums (SHA-1):

```
97a6510d91b6b818122975c8783b03066bb0931e  cf2_led_quiet_2025.02.bin
df285550621fdd59fc2cc3bd47a96a994dc097ae  cf2_stock_2025.02.bin
4e4a23c8455ce7c7c24e28fb86d19d5258c9e8e1  level3/cf2_level3_run14.bin
```

## Licence

The Crazyflie firmware is made by [Bitcraze](https://github.com/bitcraze/crazyflie-firmware) (release 2025.02, commit `16c5630`)
and is under the GPL, see `LICENSE.txt`. That also covers my changes in this folder.
