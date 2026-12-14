#!/bin/bash
# Runs every system on both benchmarks, one process at a time (no overlapping GPU/CPU load).
# Peak memory per process from /usr/bin/time -l; speech-service processes are snapshotted for Apple runs.
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=results/logs; mkdir -p $LOG results/raw/b1 results/raw/b2
APPLE=engines/apple_tts.swift
snap() { ps -axo rss=,comm= | grep -iE "speech|tts|voice" | grep -v grep > "$LOG/$1.procs.txt"; }

apple() {  # bench items voice langs tag reps
  snap "$1-$5.before"
  /usr/bin/time -l xcrun swift -O $APPLE "$2" "$3" "$4" results/raw/$1 "$5" "$6" > results/raw/$1/$5.jsonl 2> $LOG/$1-$5.err
  snap "$1-$5.after"
}
py() {  # bench items system langs reps
  /usr/bin/time -l $PY engines/run_tts.py --system "$3" --items "$2" --out results/raw/$1 --langs "$4" --reps "$5" 2> $LOG/$1-$3.err
}
B2=items/b2_assistant.jsonl; B1=items/b1_seedtts.jsonl
SAM=com.apple.voice.compact.en-US.Samantha; SIM=com.apple.ttsbundle.gryphon-neural_Simone_en-US_premium
NORA=com.apple.siri.natural.Nora; TING=com.apple.voice.compact.zh-CN.Tingting
BIN=com.apple.voice.enhanced.zh-CN.Binbin   # added 2026-12-13 (best zh-CN voice offered: no premium Mandarin voice exists)

date > $LOG/started.txt; sysctl -n vm.loadavg >> $LOG/started.txt
# ---- B2: assistant corpus, 3 repetitions
apple b2 $B2 $SAM en apple-samantha 3
apple b2 $B2 $SIM en apple-simone-neural 3
apple b2 $B2 $NORA en apple-siri-nora 3
apple b2 $B2 $TING zh,mix apple-tingting 3
apple b2 $B2 $BIN zh,mix apple-binbin-enhanced 3
py b2 $B2 kokoro-af_heart en 3
py b2 $B2 kokoro-zf_xiaoxiao-espeak zh,mix 3
py b2 $B2 kokoro-zf_xiaoxiao-misaki zh,mix 3
py b2 $B2 kokoro-zf_xiaoxiao-misaki-en zh,mix 3
py b2 $B2 kokoro-v11-zf_001-misaki zh,mix 3
for s in omnivoice-design-16 omnivoice-design-32 omnivoice-clone-16 omnivoice-clone-32; do py b2 $B2 $s en,zh,mix 3; done
# ---- B1: Seed-TTS-eval subset, 1 repetition
apple b1 $B1 $SAM en apple-samantha 1
apple b1 $B1 $SIM en apple-simone-neural 1
apple b1 $B1 $NORA en apple-siri-nora 1
apple b1 $B1 $TING zh apple-tingting 1
apple b1 $B1 $BIN zh apple-binbin-enhanced 1
py b1 $B1 kokoro-af_heart en 1
py b1 $B1 kokoro-zf_xiaoxiao-espeak zh 1
py b1 $B1 kokoro-zf_xiaoxiao-misaki zh 1
py b1 $B1 kokoro-zf_xiaoxiao-misaki-en zh 1
py b1 $B1 kokoro-v11-zf_001-misaki zh 1
for s in omnivoice-clone-16 omnivoice-clone-32 omnivoice-design-16; do py b1 $B1 $s en,zh 1; done
date > $LOG/finished.txt
