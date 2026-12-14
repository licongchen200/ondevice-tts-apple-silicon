"""Objective evaluation of every synthesized file.

    .venv/bin/python tools/evaluate.py --bench b1      # Seed-TTS-eval subset (+ human ground truth)
    .venv/bin/python tools/evaluate.py --bench b2      # assistant-domain corpus

Metrics (models from k2-fsa/TTS_eval_models, i.e. the Seed-TTS-eval / OmniVoice evaluation protocol):
  * Intelligibility. B1 follows Seed-TTS-eval exactly: Whisper-large-v3 (English, WER) and Paraformer-zh
    (Chinese, CER) with the protocol's own text post-processing. B2 additionally normalises both reference and
    hypothesis (Whisper EnglishTextNormalizer; Arabic numerals -> Chinese numerals) so that number-formatting
    conventions are not counted as synthesis errors. Code-switched items use a mixed error rate (MER): tokens
    are CJK characters plus lower-cased Latin words. Paraformer is primary for zh/mix, Whisper secondary.
  * Naturalness proxy: UTMOS22 strong (predicted MOS, trained on English BVCC; out-of-domain for Chinese).
  * Speaker similarity SIM-o: cosine similarity of WavLM-large+ECAPA-TDNN speaker embeddings between output
    and the voice prompt; and voice consistency (mean pairwise similarity across a system's outputs).
  * Signal checks: duration, peak, clipping ratio, leading/trailing silence, longest internal pause, speaking rate.
Results: results/metrics/<bench>/<system>.jsonl (+ embeddings .npz). Cached per wav; re-running resumes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import string
import sys
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
EVAL = next(Path.home().glob(".cache/huggingface/hub/models--k2-fsa--TTS_eval_models/snapshots/*"))
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ap = argparse.ArgumentParser()
ap.add_argument("--bench", choices=["b1", "b2"], required=True)
ap.add_argument("--systems", default="")
args = ap.parse_args()
ITEMS = {"b1": "items/b1_seedtts.jsonl", "b2": "items/b2_assistant.jsonl"}[args.bench]
items = {r["id"]: r for r in map(json.loads, (ROOT / ITEMS).read_text().splitlines())}
FIXED = json.loads((ROOT / "refs/fixed_refs.json").read_text())

# ------------------------------------------------------------------------------------------- text normalisation
import zhconv  # noqa: E402
from jiwer import process_words  # noqa: E402
from zhon.hanzi import punctuation as zh_punct  # noqa: E402
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer  # noqa: E402

_ENORM = EnglishTextNormalizer({})
try:
    import cn2an
except Exception:  # noqa: BLE001
    cn2an = None


def seed_post(text: str, lang: str) -> str:
    """Seed-TTS-eval post-processing (copied from omnivoice/eval/wer/seedtts.py)."""
    for x in zh_punct + string.punctuation:
        if x != "'":
            text = text.replace(x, "")
    text = text.replace("  ", " ")
    return " ".join(list(text)) if lang == "zh" else text.lower()


def zh_numerals(text: str) -> str:
    if cn2an is None:
        return text
    try:
        return cn2an.transform(text, "an2cn")
    except Exception:  # noqa: BLE001
        return text


def tokens(text: str, lang: str, bench: str) -> list[str]:
    text = zhconv.convert(text, "zh-cn")
    if bench == "b1":
        return seed_post(text, lang).split()
    if lang == "en":
        return _ENORM(text).split()
    text = zh_numerals(text).lower()
    return re.findall(r"[㐀-鿿]|[a-z0-9']+", text)


def error_rate(ref: str, hyp: str, lang: str, bench: str) -> dict:
    r, h = tokens(ref, lang, bench), tokens(hyp, lang, bench)
    if not r:
        return {"er": None}
    o = process_words(" ".join(r), " ".join(h) if h else "")
    return {"er": o.wer, "sub": o.substitutions, "del": o.deletions, "ins": o.insertions, "n_ref": len(r)}


# ------------------------------------------------------------------------------------------------- models
logging.disable(logging.WARNING)
from omnivoice.eval.utils import load_eval_waveform  # noqa: E402
from omnivoice.eval.models.utmos import UTMOS22Strong  # noqa: E402
from omnivoice.eval.models.ecapa_tdnn_wavlm import ECAPA_TDNN_WAVLM  # noqa: E402

utmos = UTMOS22Strong()
utmos.load_state_dict(torch.load(EVAL / "mos/utmos22_strong_step7459_v1.pt", map_location="cpu"))
utmos.to(DEV).eval()

sv = ECAPA_TDNN_WAVLM(feat_dim=1024, channels=512, emb_dim=256, sr=16000,
                      ssl_model_path=str(EVAL / "speaker_similarity/wavlm_large") + "/")   # loader takes dirname()
sv.load_state_dict(torch.load(EVAL / "speaker_similarity/wavlm_large_finetune.pth", map_location="cpu")["model"], strict=False)
sv.to(DEV).eval()

import transformers  # noqa: E402
transformers.logging.set_verbosity_error()
whisper = transformers.pipeline("automatic-speech-recognition", model=str(EVAL / "wer/whisper-large-v3/"),
                                dtype=torch.float32, device=DEV)
from funasr import AutoModel  # noqa: E402
paraformer = AutoModel(model=str(EVAL / "wer/paraformer-zh/"), device="cpu", disable_update=True,
                       disable_pbar=True, verbose=False)
logging.disable(logging.NOTSET)


def wav16(path: str) -> np.ndarray:
    return load_eval_waveform(path, 16000, return_numpy=True)


def asr_whisper(path: str, lang: str | None) -> str:
    kw = {"task": "transcribe"}
    if lang:
        kw["language"] = lang
    return whisper({"array": wav16(path)[: 16000 * 30], "sampling_rate": 16000}, generate_kwargs=kw)["text"].strip()


def asr_paraformer(path: str) -> str:
    return zhconv.convert(paraformer.generate(input=[path], batch_size=1, disable_pbar=True)[0]["text"], "zh-cn")


_emb_cache: dict[str, np.ndarray] = {}


@torch.no_grad()
def embed(path: str) -> np.ndarray:
    if path not in _emb_cache:
        x = load_eval_waveform(path, 16000, device=DEV, max_seconds=120)
        _emb_cache[path] = torch.nn.functional.normalize(sv([x]), dim=-1)[0].float().cpu().numpy()
    return _emb_cache[path]


@torch.no_grad()
def mos(path: str) -> float:
    return float(utmos(load_eval_waveform(path, 16000, device=DEV).unsqueeze(0), 16000).item())


def signal(path: str) -> dict:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    n = int(sr * 0.02)
    fr = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)
    voiced = db > -40
    if voiced.any():
        idx = np.flatnonzero(voiced)
        gaps, run = [], 0
        for v in voiced[idx[0]: idx[-1] + 1]:
            run = 0 if v else run + 1
            gaps.append(run)
        lead, trail, gap = idx[0] * 0.02, (len(voiced) - 1 - idx[-1]) * 0.02, max(gaps) * 0.02
    else:
        lead = trail = gap = len(x) / sr
    return {"dur_s": len(x) / sr, "peak": float(np.abs(x).max()), "clip_pct": float((np.abs(x) >= 0.999).mean() * 100),
            "rms_dbfs": float(20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)), "lead_s": float(lead),
            "trail_s": float(trail), "max_pause_s": float(gap)}


# ------------------------------------------------------------------------------------------------- systems
raw = ROOT / "results/raw" / args.bench
systems: dict[str, list[dict]] = {}
for f in sorted(raw.glob("*.jsonl")):
    systems[f.stem] = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
if args.bench == "b1":
    systems["ground-truth"] = [{"system": "ground-truth", "id": i, "wav": str(ROOT / it["gt_audio"])}
                               for i, it in items.items() if it.get("gt_audio")]
if args.systems:
    systems = {k: v for k, v in systems.items() if k in args.systems.split(",")}

out_dir = ROOT / "results/metrics" / args.bench
out_dir.mkdir(parents=True, exist_ok=True)
for name, recs in systems.items():
    out = out_dir / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    embs = dict(np.load(out_dir / f"{name}.npz")) if (out_dir / f"{name}.npz").exists() else {}
    todo = [r for r in recs if r["id"] not in done and Path(r["wav"]).exists()]
    print(f"[{args.bench}] {name}: {len(todo)} to score ({len(done)} cached)", flush=True)
    with open(out, "a") as fo:
        for r in todo:
            it = items[r["id"]]
            lang, path = it["lang"], r["wav"]
            row = {"system": name, "id": r["id"], "lang": lang, "cat": it.get("cat"), **signal(path)}
            if lang == "en":
                hyp = asr_whisper(path, "english")
                row.update(asr="whisper-large-v3", hyp=hyp, **error_rate(it["text"], hyp, "en", args.bench))
            else:
                hyp = asr_paraformer(path)
                row.update(asr="paraformer-zh", hyp=hyp, **error_rate(it["text"], hyp, "zh", args.bench))
                if lang == "mix":
                    h2 = asr_whisper(path, None)
                    e2 = error_rate(it["text"], h2, "zh", args.bench)
                    row.update(hyp_whisper=h2, er_whisper=e2["er"])
            row["utmos"] = mos(path)
            e = embed(path)
            embs[r["id"]] = e
            ref = it.get("ref_audio") or FIXED["en" if lang == "en" else "zh"]["audio"]
            row["sim_ref"] = float(np.dot(e, embed(str(ROOT / ref))))
            row["n_chars"] = len(re.sub(r"\s", "", it["text"]))
            row["n_words"] = len(it["text"].split())
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
    np.savez(out_dir / f"{name}.npz", **embs)
print("done")
