"""B1: deterministic random subset of Seed-TTS-eval (100 test-en + 100 test-zh), seed 2026."""
import json, random, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = []
for lang in ("en", "zh"):
    src = [json.loads(l) for l in (ROOT / f"data/seedtts_test_{lang}.jsonl").read_text().splitlines()]
    random.Random(2026).shuffle(src)
    for r in src[:100]:
        fix = lambda p: re.sub(r"^download/tts_eval_datasets/", "data/", p)
        gt = ROOT / "data/seedtts_testset" / lang / ("ground_truth_wavs" if lang == "en" else "wavs") / f"{r['id']}.wav"
        rows.append({"id": f"b1-{lang}-{r['id']}", "lang": lang, "cat": "seedtts", "text": r["text"],
                     "ref_audio": fix(r["ref_audio"]), "ref_text": r["ref_text"], "gt_audio": str(gt.relative_to(ROOT)) if gt.exists() else None})
(ROOT / "items/b1_seedtts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "with ground truth:", sum(1 for r in rows if r["gt_audio"]), "missing refs:", sum(1 for r in rows if not (ROOT / r["ref_audio"]).exists()))
