#!/usr/bin/env bash
# Usage: perft_times.sh [binary] [max depth]
set -euo pipefail

bin=${1:-./build/gpu-perft}
max=${2:-12}
expected=(1 20 400 8902 197281 4865609 119060324 3195901860 84998978956
  2439530234167 69352859712417 2097651003696806 62854969236701747)

if ((max < 1 || max > 12)); then
  echo "max depth must be 1 to 12" >&2
  exit 1
fi

# The first run of a new binary can be about 10 s slower.
"$bin" --startpos --depth 8 >/dev/null

printf '%5s %20s %12s %14s\n' depth nodes time speed
for ((d = 1; d <= max; d++)); do
  out=$("$bin" --startpos --depth "$d")
  nodes=$(sed -n 's/^nodes: //p' <<<"$out")
  time=$(sed -n 's/^time: //p' <<<"$out")
  nps=$(sed -n 's/^nps: //p' <<<"$out")
  if [[ $nodes != "${expected[d]}" ]]; then
    echo "depth $d: got '$nodes', expected ${expected[d]}" >&2
    exit 1
  fi
  printf '%5d %20s %12s %14s\n' "$d" "$nodes" "$time" "$nps"
done