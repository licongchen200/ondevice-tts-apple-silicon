"""Benchmark OmniVoice on Apple Silicon (MPS). Run with the OmniVoice venv:

    ~/git/projects/agent-hub/third_party/OmniVoice/.venv/bin/python bench_omnivoice.py [--dtype float16] [--device mps]

Writes omnivoice_*.wav and results_omnivoice.json next to this script.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sentences import REF, SENTENCES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps")
ap.add_argument("--dtype", default="float16")
ap.add_argument("--repeats", type=int, default=3)
args = ap.parse_args()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS


t_import = time.perf_counter()
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from omnivoice import OmniVoice  # noqa: E402

import_s = time.perf_counter() - t_import

peak_mps = 0.0


def mps_mb() -> float:
    global peak_mps
    if args.device.startswith("mps"):
        peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 1e6)
    return peak_mps


t0 = time.perf_counter()
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=args.device, dtype=getattr(torch, args.dtype))
load_s = time.perf_counter() - t0
sr = model.sampling_rate
print(f"import {import_s:.1f}s, load {load_s:.1f}s, sr={sr}, rss={rss_mb():.0f}MB mps={mps_mb():.0f}MB", flush=True)

LANG = {"en": "en", "zh": "zh", "mix": "zh"}
results = {"device": args.device, "dtype": args.dtype, "import_s": import_s, "load_s": load_s, "sr": sr, "runs": []}


def run(tag: str, key: str, steps: int, **kw):
    text = SENTENCES[key]
    times, audio = [], None
    for i in range(args.repeats):
        t = time.perf_counter()
        audio = model.generate(text=text, language=LANG[key], num_step=steps, **kw)[0]
        if args.device.startswith("mps"):
            torch.mps.synchronize()
        times.append(time.perf_counter() - t)
    dur = len(audio) / sr
    path = HERE / f"omnivoice_{tag}_{key}_s{steps}.wav"
    sf.write(path, audio, sr)
    r = {"tag": tag, "key": key, "steps": steps, "first_s": times[0], "warm_median_s": statistics.median(times[1:] or times),
         "audio_s": dur, "rtf_warm": statistics.median(times[1:] or times) / dur, "wav": str(path),
         "peak_abs": float(np.abs(audio).max()), "rss_mb": rss_mb(), "mps_mb": mps_mb()}
    results["runs"].append(r)
    print(json.dumps(r, ensure_ascii=False), flush=True)


# Warm-up call (first MPS kernels compile); timed separately as "first call after load".
t = time.perf_counter()
model.generate(text="Warm up.", language="en", num_step=16)
results["warmup_s"] = time.perf_counter() - t
print(f"warmup {results['warmup_s']:.1f}s", flush=True)

design = "female, moderate pitch"
for steps in (32, 16):
    for key in SENTENCES:
        run("design", key, steps, instruct=design)

# Voice cloning: build the prompts once (as a server would), then reuse.
t = time.perf_counter()
prompts = {k: model.create_voice_clone_prompt(ref_audio=str(HERE / p), ref_text=txt) for k, (p, txt) in REF.items()}
results["clone_prompt_s"] = time.perf_counter() - t
for key in SENTENCES:
    ref = "en" if key == "en" else "zh"
    run(f"clone-{ref}ref", key, 32, voice_clone_prompt=prompts[ref])
run("clone-enref", "mix", 32, voice_clone_prompt=prompts["en"])   # cross-lingual: English voice speaking the mixed line
run("auto", "en", 32)

results["peak_rss_mb"] = rss_mb()
results["peak_mps_mb"] = mps_mb()
(HERE / f"results_omnivoice_{args.device}_{args.dtype}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
print("peak rss", results["peak_rss_mb"], "peak mps", results["peak_mps_mb"])
