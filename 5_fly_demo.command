#!/bin/bash
# Flies the demos on the real drones. Every flight script checks the drones and asks for a "yes" itself.
source "$(dirname "$0")/scripts/common.sh"
need_setup

cat <<'MENU'
Before you start (more in docs/06_hardware.md):
  - base stations on, not moved since the last calibration
  - batteries charged (3.9 V or more), props undamaged
  - Crazyradio plugged straight into the laptop, cfclient closed
  - drones on their marks, nose along +y:  (-1, 0)  (0, 0)  (+1, 0)
  - everybody outside the flying area
Ctrl+C lands all drones. Ctrl+C twice cuts all motors.

  check      connect to all drones and show battery, base stations and position. Nothing flies
  hover      3 drones hover at 0.5 m
  marlas     live MARLAS on map B at 1 m             (flown on 10 November)
  simple     the simple rule on the same map          (flown on 10 November)
  level1     level 1, run 7, with the safety shield   (NEVER FLOWN)
  level2     level 2, one drone hovers                (NEVER FLOWN, do level2signs first)
  level2signs   motors off, checks the tilt directions by hand
  level3     level 3, one drone hovers                (NEVER FLOWN, needs the level 3 firmware)
MENU
read -r -p "Type one: " choice
case "$choice" in
  check)  "$PY" hardware/swarm_check.py ;;
  hover)  "$PY" hardware/team_fly.py plans/hover_all.json --height 0.5 ;;
  marlas) "$PY" hardware/live_fly.py --field-plan plans/live_mapB_simple_rule.json --moves 5 ;;
  simple) "$PY" hardware/team_fly.py plans/live_mapB_simple_rule.json --height 1.0 ;;
  level1) "$PY" hardware/level1_fly.py --map A ;;
  level2) "$PY" hardware/level2_fly.py --policy policies/level2_run4/policy.npz --drone cf2 --mode hover ;;
  level2signs) "$PY" hardware/level2_fly.py --check-signs --drone cf2 ;;
  level3) "$PY" hardware/level3_fly.py --drone cf2 --mode hover ;;
  *) echo "Nothing flew."; finish 1 ;;
esac
finish $?
