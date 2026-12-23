#!/bin/bash
# Build the Crazyflie firmware from source.
#
#   bash firmware/build.sh quiet                                # what is on the drones
#   bash firmware/build.sh level3 [policies/level3_run14]       # quiet + the level 3 network
#
# Needs git, make, python3 and the Arm GNU toolchain 13.2.rel1 (arm-none-eabi-gcc) on the PATH.
# Download it from Arm: https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads
# The Crazyflie source is cloned from Bitcraze once (about 300 MB) into runs/firmware/.
# You do not need this to flash: the ready binaries are in this folder.
set -e
cd "$(dirname "$0")/.."
ROOT=$PWD
WHAT=${1:-quiet}
POLICY=${2:-policies/level3_run14}
WORK=$ROOT/runs/firmware
SRC=$WORK/crazyflie-firmware
COMMIT=16c5630707e92830dcd16455a57b5560e5838735      # release 2025.02
LOG=$WORK/build_$WHAT.log

case "$WHAT" in quiet|level3) ;; *) echo "use: build.sh quiet | level3"; exit 1;; esac
command -v arm-none-eabi-gcc > /dev/null || { echo "arm-none-eabi-gcc not found, see the top of this file"; exit 1; }
mkdir -p "$WORK"
# file names end up in the binary (assert messages), so use a neutral path: same binary on every computer
export KCFLAGS="-fmacro-prefix-map=$WORK=${PATH_IN_BINARY:-/build}"

if [ ! -d "$SRC" ]; then
  git clone --recursive --branch 2025.02 https://github.com/bitcraze/crazyflie-firmware "$SRC"
fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "$SRC is not release 2025.02"; exit 1; }

# start from the clean release every time, then make the LED change
git -C "$SRC" checkout -q -- src
git -C "$SRC" apply "$ROOT/firmware/led_quiet.patch"

if [ "$WHAT" = quiet ]; then
  make -C "$SRC" cf2_defconfig > "$LOG" 2>&1
  make -C "$SRC" -j4 >> "$LOG" 2>&1 || { tail -30 "$LOG"; exit 1; }
  cp "$SRC/build/cf2.bin" "$WORK/cf2_led_quiet.bin"
  echo "built $WORK/cf2_led_quiet.bin"
  exit 0
fi

# level 3: the app in firmware/level3/app plus the weights of the policy
APP=$WORK/app
rm -rf "$APP"
cp -R firmware/level3/app "$APP"
cp "$POLICY/l3_weights.h" "$APP/src/"
mkdir -p "$APP/build"
cd "$APP"
make -C "$SRC" KBUILD_OUTPUT="$APP/build" OOT="$APP" alldefconfig > "$LOG" 2>&1

# Trap on a Mac: the firmware merges app-config with a script that needs GNU sed and readlink. On macOS
# that fails WITHOUT stopping the build, and you get a firmware without the network in it.
# So the options are written into the config here, and checked again after the build.
grep -vE 'CONFIG_(APP_ENABLE|APP_PRIORITY|APP_STACKSIZE|CONTROLLER_OOT)[ =]' build/.config > build/config.new
cat app-config >> build/config.new
mv build/config.new build/.config
make -j4 CRAZYFLIE_BASE="$SRC" OOT_CONFIG=/nonexistent >> "$LOG" 2>&1 || { tail -30 "$LOG"; exit 1; }

while read -r option; do
  grep -qx "$option" build/.config || { echo "ERROR: $option is missing in the build"; exit 1; }
done < app-config
cp build/cf2.bin "$WORK/cf2_level3.bin"
cd "$ROOT"
python3 scripts/check_firmware.py "$WORK/cf2_level3.bin" "$POLICY" || exit 1
echo "built $WORK/cf2_level3.bin"
