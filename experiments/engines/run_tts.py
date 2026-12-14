"""Synthesis harness for the Python systems (Kokoro-82M via kokoro-onnx, OmniVoice via PyTorch/MPS).

Each system runs in its own process so load time and peak memory are attributable:

    .venv/bin/python engines/run_tts.py --system omnivoice-clone-16 --items items/b2_assistant.jsonl \
        --out results/raw/b2 --reps 3

Output: <out>/<system>.jsonl (one record per item, same schema as apple_tts.swift) and <out>/<system>/<id>.wav
(last repetition). Timing is wall-clock around the synthesis call only; for non-streaming systems the time to
first audio equals the total synthesis time.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KOKORO_DIR = Path(os.environ.get("KOKORO_DIR", Path.home() / "git/projects/jobhunt/.local/voice"))   # existing kokoro-v1.0 files (no second copy)
KOKORO_ZH_DIR = Path(os.environ.get("KOKORO_ZH_DIR", Path.home() / "git/projects/agent-hub/voice/models"))  # kokoro-v1.1-zh files (Agent Hub's copy)
FIXED_REFS = json.loads((ROOT / "refs" / "fixed_refs.json").read_text()) if (ROOT / "refs" / "fixed_refs.json").exists() else {}

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--langs", default="en,zh,mix")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

proc_start = psutil.Process().create_time()
langs = set(args.langs.split(","))
items = [json.loads(l) for l in Path(args.items).read_text().splitlines() if l.strip()]
items = [it for it in items if it["lang"] in langs]
if args.limit:
    items = items[: args.limit]
out_dir = Path(args.out) / args.system
out_dir.mkdir(parents=True, exist_ok=True)
sysname = args.system


def cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


# ---------------------------------------------------------------------------------------------- systems
class Kokoro:
    """kokoro-onnx 0.6.1 (ONNX Runtime, CPU). g2p: 'espeak' (kokoro-onnx default), 'misaki' (official zh G2P, default
    settings) or 'misaki-en'. For Kokoro v1.0 misaki uses its legacy path, which copies non-Han segments through as raw
    letters (en_callable only applies to the v1.1 front end), so Latin words reach the model as if they were IPA.
    'misaki-en' is the same legacy path with every Latin-script segment phonemised by eSpeak en-us, the front end
    Kokoro uses for English."""

    def __init__(self, voice: str, g2p: str):
        from kokoro_onnx import Kokoro as K
        self.k = K(str(KOKORO_DIR / "kokoro-v1.0.onnx"), str(KOKORO_DIR / "voices-v1.0.bin"))
        self.voice, self.g2p = voice, g2p
        if g2p.startswith("misaki"):
            from misaki import zh
            self.zh = zh.ZHG2P() if g2p == "misaki" else self._misaki_en
        self.desc = f"Kokoro-82M v1.0 / kokoro-onnx 0.6.1 / {voice} / g2p={g2p}"

    def _misaki_en(self, text):
        import re
        import cn2an
        import jieba
        from misaki.zh import ZHG2P
        text = ZHG2P.map_punctuation(cn2an.transform(text, "an2cn"))
        out = []
        for seg in re.findall("[\u4E00-\u9FFF]+|[^\u4E00-\u9FFF]+", text):
            if re.match("[\u4E00-\u9FFF]", seg):
                out.append(" ".join(ZHG2P.word2ipa(w) for w in jieba.lcut(seg, cut_all=False)))
            elif re.search("[A-Za-z]", seg):
                out.append(" " + self.k.tokenizer.phonemize(seg, "en-us") + " ")
            else:
                out.append(seg)
        return "".join(out).replace(chr(815), ""), None

    def __call__(self, it):
        lang = "en-us" if it["lang"] == "en" else "cmn"
        if self.g2p.startswith("misaki") and it["lang"] != "en":
            ph, _ = self.zh(it["text"])
            x, sr = self.k.create(ph, voice=self.voice, speed=1.0, is_phonemes=True)
        else:
            x, sr = self.k.create(it["text"], voice=self.voice, speed=1.0, lang=lang)
        return np.asarray(x, np.float32), sr


class KokoroZH:
    """Kokoro-82M v1.1-zh (kokoro-onnx 0.6.1, CPU) with misaki's v1.1 Mandarin front end, as Agent Hub uses it.
    English words in code-switched text go through misaki's en_callable hook, here eSpeak en-us (Kokoro's English
    front end). Speed follows the model author's length curve (samples/make_zh.py in hexgrad/Kokoro-82M-v1.1-zh)."""

    def __init__(self, voice: str):
        from kokoro_onnx import Kokoro as K
        from misaki import zh
        self.k = K(str(KOKORO_ZH_DIR / "kokoro-v1.1-zh.onnx"), str(KOKORO_ZH_DIR / "voices-v1.1-zh.bin"))
        self.g2p = zh.ZHG2P(version="1.1", en_callable=lambda t: self.k.tokenizer.phonemize(t, "en-us"))
        self.voice = voice
        self.desc = f"Kokoro-82M v1.1-zh / kokoro-onnx 0.6.1 / {voice} / g2p=misaki-1.1+en_callable"

    @staticmethod
    def speed(n: int) -> float:
        return 1.1 * (1.0 if n <= 83 else (1 - (n - 83) / 500 if n < 183 else 0.8))

    def __call__(self, it):
        ph, _ = self.g2p(it["text"]) if it["lang"] != "en" else (self.k.tokenizer.phonemize(it["text"], "en-us"), None)
        x, sr = self.k.create(ph, voice=self.voice, speed=self.speed(len(ph)), is_phonemes=True)
        return np.asarray(x, np.float32), sr


class OmniVoice:
    """OmniVoice 0.2.1 (PyTorch 2.8, MPS, fp16). mode: design (instruct) | clone (per-item or fixed reference)."""

    def __init__(self, mode: str, steps: int):
        import torch
        from omnivoice import OmniVoice as OV
        self.torch = torch
        self.m = OV.from_pretrained("k2-fsa/OmniVoice", device_map="mps", dtype=torch.float16)
        self.mode, self.steps, self.prompts = mode, steps, {}
        self.desc = f"OmniVoice 0.2.1 / k2-fsa/OmniVoice / mps fp16 / {mode} / NFE={steps}"

    def prompt(self, audio: str, text: str):
        if audio not in self.prompts:   # built once per reference clip, as a deployed system would cache it
            self.prompts[audio] = self.m.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
        return self.prompts[audio]

    def __call__(self, it):
        lang = "en" if it["lang"] == "en" else "zh"
        kw = {}
        if self.mode == "design":
            kw["instruct"] = "female"
        else:
            if it.get("ref_audio"):
                ra, rt = str(ROOT / it["ref_audio"]), it["ref_text"]
            else:
                ref = FIXED_REFS["en" if it["lang"] == "en" else "zh"]
                ra, rt = str(ROOT / ref["audio"]), ref["text"]
            kw["voice_clone_prompt"] = self.prompt(ra, rt)
        self.torch.manual_seed(0)
        x = self.m.generate(text=it["text"], language=lang, num_step=self.steps, **kw)[0]
        self.torch.mps.synchronize()
        return np.asarray(x, np.float32), self.m.sampling_rate


def build(name: str):
    if name == "kokoro-af_heart":
        return Kokoro("af_heart", "espeak")
    if name == "kokoro-zf_xiaoxiao-espeak":
        return Kokoro("zf_xiaoxiao", "espeak")
    if name == "kokoro-zf_xiaoxiao-misaki":
        return Kokoro("zf_xiaoxiao", "misaki")
    if name == "kokoro-zf_xiaoxiao-misaki-en":
        return Kokoro("zf_xiaoxiao", "misaki-en")
    if name == "kokoro-v11-zf_001-misaki":
        return KokoroZH("zf_001")
    if name.startswith("omnivoice-"):
        _, mode, steps = name.split("-")
        return OmniVoice(mode, int(steps))
    raise SystemExit(f"unknown system {name}")


t0 = time.perf_counter()
engine = build(sysname)
load_s = time.perf_counter() - t0
warm = {"id": "warmup", "lang": "en", "text": "Hello, this is a warm-up sentence."}
if items and items[0].get("ref_audio"):
    warm.update(ref_audio=items[0]["ref_audio"], ref_text=items[0]["ref_text"], lang=items[0]["lang"])
t0 = time.perf_counter()
engine(warm)
first_call_s = time.perf_counter() - t0
cold_s = time.time() - proc_start   # process start -> first audio available (imports + load + first call)
print(f"[{sysname}] load {load_s:.2f}s first call {first_call_s:.2f}s cold {cold_s:.2f}s", file=sys.stderr, flush=True)

with open(Path(args.out) / f"{sysname}.jsonl", "w") as fo:
    for n, it in enumerate(items, 1):
        totals, cpus, x, sr = [], [], None, None
        for _ in range(args.reps):
            c0, t = cpu(), time.perf_counter()
            x, sr = engine(it)
            totals.append(time.perf_counter() - t)
            cpus.append(cpu() - c0)
        wav = out_dir / f"{it['id']}.wav"
        sf.write(wav, x, sr, subtype="PCM_16")
        rec = {"system": sysname, "id": it["id"], "ttfa_s": totals, "total_s": totals, "cpu_s": cpus,
               "audio_s": len(x) / sr, "sr": sr, "wav": str(wav), "cold_s": cold_s, "load_s": load_s,
               "first_call_s": first_call_s, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
               "desc": engine.desc}
        if hasattr(engine, "torch"):
            rec["mps_driver_mb"] = engine.torch.mps.driver_allocated_memory() / 1e6
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fo.flush()
        if n % 20 == 0:
            print(f"[{sysname}] {n}/{len(items)}", file=sys.stderr, flush=True)
