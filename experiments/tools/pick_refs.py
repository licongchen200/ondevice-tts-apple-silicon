"""Pick the fixed voice-clone references for B2: among Seed-TTS-eval prompts of 4-8 s (30 random per language,
seed 7), take the one with the highest UTMOS. Prompts used in B1 are excluded. Writes refs/fixed_refs.json."""
import json, random, shutil
from pathlib import Path
import soundfile as sf, torch
from omnivoice.eval.models.utmos import UTMOS22Strong
from omnivoice.eval.utils import load_eval_waveform
ROOT = Path(__file__).resolve().parents[1]
EVAL = next(Path.home().glob(".cache/huggingface/hub/models--k2-fsa--TTS_eval_models/snapshots/*"))
dev = torch.device("mps")
m = UTMOS22Strong(); m.load_state_dict(torch.load(EVAL / "mos/utmos22_strong_step7459_v1.pt", map_location="cpu")); m.to(dev).eval()
used = {json.loads(l)["ref_audio"] for l in (ROOT / "items/b1_seedtts.jsonl").read_text().splitlines()}
out = {}
for lang in ("en", "zh"):
    seen, cands = set(), []
    for l in (ROOT / f"data/seedtts_test_{lang}.jsonl").read_text().splitlines():
        r = json.loads(l); p = r["ref_audio"].replace("download/tts_eval_datasets/", "data/")
        if p in seen or p in used: continue
        seen.add(p); info = sf.info(ROOT / p)
        if 4.0 <= info.duration <= 8.0: cands.append((p, r["ref_text"], info.duration))
    random.Random(7).shuffle(cands)
    scored = []
    with torch.no_grad():
        for p, t, d in cands[:30]:
            s = m(load_eval_waveform(str(ROOT / p), 16000, device=dev).unsqueeze(0), 16000).item()
            scored.append((s, p, t, d))
    s, p, t, d = max(scored)
    dst = ROOT / "refs" / f"ref_{lang}.wav"; shutil.copy(ROOT / p, dst)
    out[lang] = {"audio": f"refs/ref_{lang}.wav", "text": t, "source": p, "utmos": round(s, 3), "duration_s": round(d, 2),
                 "candidates": len(cands), "median_utmos_of_30": round(sorted(x[0] for x in scored)[15], 3)}
    print(lang, out[lang])
(ROOT / "refs/fixed_refs.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
