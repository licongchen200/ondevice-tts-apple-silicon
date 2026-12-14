#!/bin/bash
# Resident memory of Apple's speech-synthesis audio-unit extensions (*AUSP.appex: MauiAUSP for compact voices,
# SiriAUSP for neural/Siri voices) while the harness synthesises the B2 corpus once with one voice.
# Prints: tag, process, RSS before (MB, 0 if not running), peak RSS during synthesis (MB). Sampled every 0.2 s.
# usage: tools/apple_service_mem.sh <voice-id> <langs> <tag>
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
ps -axo pid=,rss=,comm= | grep "AUSP.appex" | grep -v grep > $OUT/before
xcrun swift -O engines/apple_tts.swift items/b2_assistant.jsonl "$1" "$2" $OUT "$3" 1 > /dev/null 2>&1 &
P=$!; : > $OUT/samples
while kill -0 $P 2>/dev/null; do ps -axo pid=,rss=,comm= | grep "AUSP.appex" | grep -v grep >> $OUT/samples; sleep 0.2; done
awk -v tag="$3" 'NR==FNR{n=$3; sub(/.*\//,"",n); b[n]=$2; next}
  {n=$3; sub(/.*\//,"",n); if($2>m[n])m[n]=$2}
  END{for(n in m) printf "%s\t%s\t%d\t%d\n", tag, n, b[n]/1024, m[n]/1024}' $OUT/before $OUT/samples
rm -rf $OUT
