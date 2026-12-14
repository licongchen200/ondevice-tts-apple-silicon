"""Benchmark the voice module's current TTS (KokoroTTS) on the same sentences. Run from voice/:

    uv run python omnivoice-test/bench_kokoro.py

Chinese is measured with each engine KokoroTTS can use: local Kokoro zf_xiaoxiao (espeak cmn) and macOS say
Tingting (what the configured "edge" engine falls back to when edge-tts is not installed / offline).
"""
from __future__ import annotations

import json
import resource
import statistics
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sentences import SENTENCES  # noqa: E402

import numpy as np  # noqa: E402

t0 = time.perf_counter()
from agent_hub_voice.config import load_config  # noqa: E402
from agent_hub_voice.tts import KokoroTTS  # noqa: E402

cfg = load_config()
tts = KokoroTTS.from_config(cfg)
tts.pause_ms = 0
tts.load()
load_s = time.perf_counter() - t0
print(f"load {load_s:.2f}s model={tts.model_path}")


def write(path: Path, x: np.ndarray, sr: int):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


results = {"load_s": load_s, "runs": []}
t = time.perf_counter(); tts.synth("Warm up.", "en"); results["warmup_s"] = time.perf_counter() - t

for engine, keys in (("kokoro", ["en", "zh", "mix"]), ("say", ["zh", "mix"])):
    tts.zh_engine = engine
    for key in keys:
        times = []
        for _ in range(3):
            t = time.perf_counter()
            x, sr = tts.synth(SENTENCES[key], "zh" if key != "en" else "en")
            times.append(time.perf_counter() - t)
        tag = "kokoro" if key == "en" else tts.last_engine.split(":")[0]
        path = HERE / f"current_{tag}_{key}.wav"
        write(path, x, sr)
        r = {"engine": tts.last_engine, "key": key, "first_s": times[0], "warm_median_s": statistics.median(times[1:]),
             "audio_s": len(x) / sr, "rtf_warm": statistics.median(times[1:]) / (len(x) / sr), "wav": str(path),
             "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        results["runs"].append(r)
        print(json.dumps(r, ensure_ascii=False))
    if engine == "kokoro":
        pass

results["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
(HERE / "results_kokoro.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
