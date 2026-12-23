#!/bin/bash
# Makes the Python environment (.venv) and installs what the project needs. Run it once.
source "$(dirname "$0")/scripts/common.sh"

PYTHON=""
for p in python3.11 python3.12 python3.13 "$HOME/miniconda3/bin/python3" /opt/homebrew/bin/python3 python3; do
  # on a Mac without the developer tools /usr/bin/python3 only opens an install window, so skip it
  [ "$(command -v "$p")" = /usr/bin/python3 ] && ! xcode-select -p > /dev/null 2>&1 && continue
  if command -v "$p" > /dev/null && "$p" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))'; then
    PYTHON=$p
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "Python 3.11, 3.12 or 3.13 is needed. Install it from https://www.python.org/downloads/ and run this again."
  finish 1
fi

echo "Using $($PYTHON --version) ($PYTHON)"
[ -x "$PY" ] || "$PYTHON" -m venv .venv || finish 1
echo "Installing the packages (about 1 GB on disk, a few minutes)..."
"$PY" -m pip install -q --disable-pip-version-check -r requirements.txt || finish 1
"$PY" -c "import torch, numpy, cflib; print('Installed: torch', torch.__version__, ' numpy', numpy.__version__)" || finish 1
echo
echo "Setup is done. Next: 2_check_everything.command"
finish
