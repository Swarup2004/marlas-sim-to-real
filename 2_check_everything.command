#!/bin/bash
# Checks the whole project without a drone and writes runs/check/REPORT.md.
source "$(dirname "$0")/scripts/common.sh"
need_setup
"$PY" scripts/check_all.py "$@"
finish $?
