#!/bin/sh
# Build "Portrait Plotter.app" next to the project. Usage: launcher/build.sh [output-dir] [port]
set -e
here=$(cd "$(dirname "$0")" && pwd); project=$(dirname "$here")
out=${1:-$project}; port=${2:-8765}
[ -x "$project/.venv/bin/python" ] || { echo "no .venv in $project - create it first (see README)"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
sed -e "s|@PROJECT@|$project|" -e "s|@PORT@|$port|" "$here/launcher.applescript.in" > "$tmp/launcher.applescript"
rm -rf "$out/Portrait Plotter.app"
osacompile -s -o "$out/Portrait Plotter.app" "$tmp/launcher.applescript"
echo "built $out/Portrait Plotter.app"
