#!/bin/sh
# Starts the IBlabSeq Launcher (what the app icon runs). Refreshes the launcher first when online.
DIR="$HOME/.labseq/launcher"
REF="$(cat "$DIR/ref" 2>/dev/null || echo main)"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
URL="https://raw.githubusercontent.com/IvanBedzhov/labseq-app/$REF/packaging/launcher"
if curl -fsSL -m 6 "$URL/iblabseq_launcher.py" -o "$DIR/iblabseq_launcher.py.new" 2>/dev/null; then
  mv "$DIR/iblabseq_launcher.py.new" "$DIR/iblabseq_launcher.py"
  curl -fsSL -m 4 "$URL/sizes.json" -o "$DIR/sizes.json" 2>/dev/null || true
else
  rm -f "$DIR/iblabseq_launcher.py.new"
fi
export LABSEQ_REF="$REF"
exec uv run --python 3.13 --no-project "$DIR/iblabseq_launcher.py" >"$DIR/launcher.log" 2>&1
