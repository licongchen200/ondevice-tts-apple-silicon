#!/bin/bash
# Timing for every system in ONE session, back to back: B2 corpus, ROUNDS full passes over all systems in a fixed
# order, REPS runs per utterance per pass, one process per system and pass (no overlapping CPU/GPU load).
# Then the Apple speech-service memory for every Apple voice. The 1-minute load average is logged before and after
# every system; nothing else is started while it runs.
#   ./run_timing.sh [session-name] [rounds] [reps]      -> results/timing/<session>/
set -u
cd "$(dirname "$0")"
S=results/timing/${1:-$(date +%Y-%m-%d)}; ROUNDS=${2:-2}; REPS=${3:-3}
PY=.venv/bin/python; APPLE=engines/apple_tts.swift; B2=items/b2_assistant.jsonl
mkdir -p $S/logs
SAM=com.apple.voice.compact.en-US.Samantha; SIM=com.apple.ttsbundle.gryphon-neural_Simone_en-US_premium
NORA=com.apple.siri.natural.Nora; TING=com.apple.voice.compact.zh-CN.Tingting; BIN=com.apple.voice.enhanced.zh-CN.Binbin
load() { sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; }
note() { printf "%s\t%s\t%s\t%s\n" "$(date +%H:%M:%S)" "$1" "$2" "$(load)" >> $S/load.tsv; }
apple() {  # voice langs tag round
  note "$3 r$4" before
  /usr/bin/time -l xcrun swift -O $APPLE $B2 "$1" "$2" $S/r$4 "$3" $REPS > $S/r$4/$3.jsonl 2> $S/logs/r$4-$3.err
  note "$3 r$4" after
}
py() {  # system langs round
  note "$1 r$3" before
  /usr/bin/time -l $PY engines/run_tts.py --system "$1" --items $B2 --out $S/r$3 --langs "$2" --reps $REPS 2> $S/logs/r$3-$1.err
  note "$1 r$3" after
}
{ date; sw_vers -productVersion; sysctl -n machdep.cpu.brand_string; pmset -g batt | head -1; echo "rounds=$ROUNDS reps=$REPS"; } > $S/session.txt
for r in $(seq 1 $ROUNDS); do
  mkdir -p $S/r$r
  apple $SAM en apple-samantha $r
  apple $SIM en apple-simone-neural $r
  apple $NORA en apple-siri-nora $r
  apple $TING zh,mix apple-tingting $r
  apple $BIN zh,mix apple-binbin-enhanced $r
  py kokoro-af_heart en $r
  py kokoro-zf_xiaoxiao-espeak zh,mix $r
  py kokoro-zf_xiaoxiao-misaki zh,mix $r
  py kokoro-zf_xiaoxiao-misaki-en zh,mix $r
  py kokoro-v11-zf_001-misaki zh,mix $r
  for s in omnivoice-design-16 omnivoice-design-32 omnivoice-clone-16 omnivoice-clone-32; do py $s en,zh,mix $r; done
done
: > $S/apple_service_mem.tsv
for v in "$SAM en apple-samantha" "$SIM en apple-simone-neural" "$NORA en apple-siri-nora" "$TING zh,mix apple-tingting" "$BIN zh,mix apple-binbin-enhanced"; do
  set -- $v; note "$3 service-mem" before; tools/apple_service_mem.sh "$1" "$2" "$3" >> $S/apple_service_mem.tsv; note "$3 service-mem" after
done
date >> $S/session.txt
