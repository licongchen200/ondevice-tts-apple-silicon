#!/bin/bash
# The two systems added on 2026-12-13 (Apple Binbin enhanced, Kokoro v1.1-zh + misaki): synthesis for the quality
# tables, same settings as run_all.sh. Timing for every system comes from run_timing.sh (one session).
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=results/logs; mkdir -p $LOG results/raw/b1 results/raw/b2
APPLE=engines/apple_tts.swift
BIN=com.apple.voice.enhanced.zh-CN.Binbin
B2=items/b2_assistant.jsonl; B1=items/b1_seedtts.jsonl
apple() { /usr/bin/time -l xcrun swift -O $APPLE "$2" "$3" "$4" results/raw/$1 "$5" "$6" > results/raw/$1/$5.jsonl 2> $LOG/$1-$5.err; }
py() { /usr/bin/time -l $PY engines/run_tts.py --system "$3" --items "$2" --out results/raw/$1 --langs "$4" --reps "$5" 2> $LOG/$1-$3.err; }
apple b2 $B2 $BIN zh,mix apple-binbin-enhanced 3
py b2 $B2 kokoro-v11-zf_001-misaki zh,mix 3
apple b1 $B1 $BIN zh apple-binbin-enhanced 1
py b1 $B1 kokoro-v11-zf_001-misaki zh 1
