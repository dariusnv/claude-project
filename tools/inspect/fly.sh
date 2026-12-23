#!/bin/bash
# fly.sh <label> [track]: a test flight of root `inspect` (made with mkroot.sh from a build with
# `--features inspect`) that takes the frame's buffers every 4 s and checks them (check.py).
# The findings go to E:/scratch/inspect/<label>/found.txt, the views beside it.
label=$1 track=${2:-up-yard}
# (quiet.sh takes a command that names run_flight.sh for a flight.)
[ -z "$QUIET_HELD" ] && exec bash /e/scratch/ft/impl/quiet.sh bash "$0" "$label" "$track" run_flight.sh
here=$(cd "$(dirname "$0")" && pwd)
to=/e/scratch/inspect/$label from=/e/scratch/ft/impl/gemini/roots/inspect/bin/inspect log=$to/flight.log
rm -rf "$to" "$from"; mkdir -p "$to" "$from"; : > "$log"
( until grep -q 'phase flight' "$log"; do sleep .2; done
  start=$(date +%s%N)
  for ((i = 0; ; i++)); do
    while (( ($(date +%s%N) - start) / 1000000 < i * 4000 + 2200 )); do sleep .05; done
    printf 'stop%02d' $i > "$from/part" && mv "$from/part" "$from/ask"
  done ) &
asks=$!
( while :; do
    for f in "$from"/stop*/3.json; do
      [ -f "$f" ] || continue
      d=$(dirname "$f")
      nice -n 10 uv run -q --with numpy --with pillow python "$(cygpath -m "$here/check.py")" "$(cygpath -m "$d")" "$(cygpath -m "$to")" >> "$to/found.txt" 2>&1
      rm -r "$d"
    done
    [ -f "$to/over" ] && break
    sleep 1
  done ) &
checks=$!
(cd /e/scratch/ft/impl/gemini && bash run_flight.sh inspect "inspect-$label" "$track" 'E:\scratch\ft\impl\gemini\settings\up' 'E:\scratch\ft\impl\gemini\cache-base' 2700) > "$log" 2>&1
code=$?
kill $asks; touch "$to/over"; wait $checks
echo "flight $code"; cat "$to/found.txt"
