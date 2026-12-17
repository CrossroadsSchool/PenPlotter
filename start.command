#!/bin/sh
# Portrait Plotter: one-step setup + start (macOS / Linux). Safe to run every time.
#   - creates .venv and installs the dependencies the first time (or when requirements change)
#   - downloads the face + background-removal models if missing (in the app itself)
#   - starts the app and opens it in your browser
# Extra arguments are passed to the app, e.g.  ./start.command --port 9000
cd "$(dirname "$0")" || exit 1

pick_python() {
  for c in python3.13 python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] < (3, 14) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}

if [ ! -x .venv/bin/python ]; then
  PY=$(pick_python) || {
    echo "Portrait Plotter needs Python 3.9 - 3.13, and none was found."
    echo "Install the current release from https://www.python.org/downloads/ and run this again."
    printf "Press Return to close."; read -r _; exit 1
  }
  echo "Creating the Python environment with $PY ..."
  "$PY" -m venv .venv || { echo "Could not create .venv"; printf "Press Return to close."; read -r _; exit 1; }
fi

STAMP=.venv/.requirements-installed
WANT=$(cat requirements.txt | (shasum -a 256 2>/dev/null || sha256sum) | cut -d' ' -f1)
if [ "$(cat "$STAMP" 2>/dev/null)" != "$WANT" ]; then
  echo "Installing dependencies (a few minutes the first time) ..."
  .venv/bin/python -m pip install --quiet --upgrade pip &&
  .venv/bin/python -m pip install -r requirements.txt || {
    echo "Dependency install failed - see the messages above."
    printf "Press Return to close."; read -r _; exit 1
  }
  echo "$WANT" > "$STAMP"
fi

exec .venv/bin/python -m portrait_plotter "$@"
