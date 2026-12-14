"""End-to-end: the voice module's OmniVoiceTTS backend (worker process) on the real model. Run from voice/:
    .venv/bin/python omnivoice-test/e2e_backend.py
"""
import resource, sys, time, wave
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sentences import SENTENCES, REF
from agent_hub_voice.config import load_config
from agent_hub_voice.omnivoice_tts import make_tts

cfg = load_config()
for mode in ("design", "clone"):
    cfg.raw["tts"]["engine"] = "omnivoice"
    o = cfg.raw["tts"]["omnivoice"]
    if mode == "clone":
        o.update(ref_audio=str(HERE / REF["en"][0]), ref_text=REF["en"][1], ref_audio_zh=str(HERE / REF["zh"][0]), ref_text_zh=REF["zh"][1])
    tts = make_tts(cfg)
    t = time.perf_counter(); tts.load(); load_s = time.perf_counter() - t
    tts.synth("Warm up.", "en")
    print(f"[{mode}] {type(tts).__name__} load+worker start {load_s:.1f}s")
    for key, text in SENTENCES.items():
        lang = "zh" if key != "en" else "en"
        t = time.perf_counter()
        parts = [tts.synth(s, lang) for s in tts.sentences(text, lang)]
        dt = time.perf_counter() - t
        x = np.concatenate([p[0] for p in parts]); sr = parts[0][1]
        path = HERE / f"backend_{mode}_{key}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        print(f"  {key}: {dt:.2f}s for {len(x)/sr:.2f}s audio (RTF {dt/(len(x)/sr):.2f}) engine={tts.last_engine} -> {path.name}")
    tts.close()
print("voice-process peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
