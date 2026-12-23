#!/bin/bash
# Writes one of the firmware files to one drone over the radio. Asks before it does anything.
source "$(dirname "$0")/scripts/common.sh"
need_setup

"$PY" scripts/check_firmware.py || { echo "A firmware file is damaged. Not flashing."; finish 1; }
cat <<'MENU'

Which firmware?
  1  quiet LED firmware     the latest one on the drones (cf1 to cf4)
  2  stock 2025.02          the same version without the LED change, to go back
  3  level 3, run 14        quiet LED firmware + the network. NEVER FLOWN, read firmware/README.md first
MENU
read -r -p "Type 1, 2 or 3: " n
case "$n" in
  1) FILE=firmware/cf2_led_quiet_2025.02.bin ;;
  2) FILE=firmware/cf2_stock_2025.02.bin ;;
  3) FILE=firmware/level3/cf2_level3_run14.bin ;;
  *) echo "Nothing was flashed."; finish 1 ;;
esac
read -r -p "Which drone (1, 2, 3 or 4)? " d
case "$d" in 1|2|3|4) ;; *) echo "Nothing was flashed."; finish 1 ;; esac
URI=radio://0/80/2M/E7E7E7E70$d

echo
echo "This writes $FILE to cf$d ($URI)."
echo "Before you say yes: battery charged, props clear, drone close to the radio, cfclient closed, other drones off."
read -r -p "Type yes to flash: " answer
[ "$answer" = yes ] || { echo "Nothing was flashed."; finish 1; }

if [ ! -x .venv/bin/cfloader ]; then
  echo "Installing Bitcraze's client for the cfloader command (once)..."
  "$PY" -m pip install -q --disable-pip-version-check -r requirements-flash.txt || finish 1
fi
# stm32-fw = only the main processor. The radio chip and the Lighthouse deck are not touched.
.venv/bin/cfloader flash "$FILE" stm32-fw -w "$URI" || { echo "Flashing failed. Restart the drone and try again."; finish 1; }
echo
echo "Done. If cf$d does not answer, switch it off and on once."
echo "Now check it with:  .venv/bin/python hardware/swarm_check.py"
echo "Then fly it alone and low before it flies with others."
finish
