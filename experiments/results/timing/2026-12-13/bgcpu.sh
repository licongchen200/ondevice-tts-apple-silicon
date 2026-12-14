#!/bin/bash
# Background CPU while run_timing.sh runs: every 30 s, summed %CPU of all processes except the harness itself
# (python run_tts.py, swift/apple_tts, the speech AUSP extensions, ps/awk), and the top other process. 100% = one core.
while pgrep -f run_timing.sh > /dev/null; do
  ps -axo pcpu=,command= | awk -v t="$(date +%H:%M:%S)" '
    /run_tts.py|apple_tts|swift-frontend|swift |AUSP|ps -axo|awk / {next}
    {s+=$1; if ($1>m) {m=$1; c=$2}} END {sub(/.*\//,"",c); printf "%s\t%.1f\t%.1f\t%s\n", t, s, m, c}'
  sleep 30
done
