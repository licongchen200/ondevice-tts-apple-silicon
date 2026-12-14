"""Objective checks on every WAV here (no listening): duration, peak, clipping, loudness, silences, and an ASR
round-trip with the voice module's own faster-whisper "small" model (character error rate vs. the input text).

    cd voice && .venv/bin/python omnivoice-test/analyze.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sentences import SENTENCES  # noqa: E402


def load(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, raw = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 4:   # soundfile writes float WAVs as PCM_16 by default, but be safe
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2**31
    else:
        raise ValueError(sw)
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), sr


def silences(x: np.ndarray, sr: int, db: float = -40.0, frame_ms: int = 20):
    n = int(sr * frame_ms / 1000)
    frames = x[: len(x) // n * n].reshape(-1, n)
    level = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-9)
    voiced = level > db
    if not voiced.any():
        return len(x) / sr, 0.0, 0.0
    idx = np.flatnonzero(voiced)
    lead, trail = idx[0] * frame_ms / 1000, (len(voiced) - 1 - idx[-1]) * frame_ms / 1000
    gaps, run = [], 0
    for v in voiced[idx[0]: idx[-1] + 1]:
        run = 0 if v else run + 1
        gaps.append(run)
    return lead, trail, max(gaps) * frame_ms / 1000


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[\W_]+", "", s)


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(1, len(r))


from faster_whisper import WhisperModel  # noqa: E402

asr = WhisperModel("small", device="cpu", compute_type="int8")
rows = []
for p in sorted(HERE.glob("*.wav")):
    key = next((k for k in SENTENCES if p.stem.endswith(f"_{k}") or f"_{k}_s" in p.stem), None)
    if key is None:
        continue
    x, sr = load(p)
    peak = float(np.abs(x).max())
    lead, trail, gap = silences(x, sr)
    x16 = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)), x).astype(np.float32)
    segs, info = asr.transcribe(x16, beam_size=5, language=None if key == "mix" else key,
                                initial_prompt="以下是普通话的句子。" if key != "en" else None)
    hyp = "".join(s.text for s in segs).strip()
    rows.append({"file": p.name, "key": key, "dur_s": round(len(x) / sr, 2), "peak": round(peak, 3),
                 "clip_pct": round(100 * float((np.abs(x) >= 0.999).mean()), 3),
                 "rms_dbfs": round(float(20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)), 1),
                 "lead_s": float(lead), "trail_s": float(trail), "max_gap_s": float(gap),
                 "cer": round(cer(SENTENCES[key], hyp), 3), "asr": hyp})
    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
(HERE / "analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
