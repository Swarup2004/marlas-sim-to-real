# Used by the .command files. Goes to the repo folder and finds the Python environment.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY=.venv/bin/python

finish() {            # keep the window open when it was started with a double click
  echo
  [ -t 0 ] && read -r -p "Press Enter to close. " _
  exit "${1:-0}"
}

need_setup() {
  if [ ! -x "$PY" ]; then
    echo "Run 1_setup.command first."
    finish 1
  fi
}
