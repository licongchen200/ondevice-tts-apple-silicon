"""Turn downloaded listening-test ratings into MOS per system and language (and a LaTeX table for the paper).

    python3 listening-test/mos.py [responses dir or files ...]      # default: listening-test/responses/
    python3 listening-test/mos.py --dry-run DIR                       # print only, write nothing

Input: the ratings-<listener>.json or .csv files the page (index.html) downloads; key.json maps stimulus ids to
systems. Standard library only (no numpy needed).

Screening (PLAN.md): a listener is dropped if they rated the low anchors (3.5 kHz low-pass) 4 or 5 more than once
in total, or if fewer than 10 ratings came back. Tests B and C (Mandarin, code-switched) keep only listeners who report
native or fluent Mandarin; test A keeps native or fluent English speakers.

Output: a table on stdout, listening-test/mos.json and paper/tables/mos.tex. MOS = mean of all ratings for a system
and language; 95% CI from a two-level bootstrap (resample listeners, then that listener's ratings), 10,000 draws.
"""
from __future__ import annotations

import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE.parent / "paper/tables"
KEY = json.loads((HERE / "key.json").read_text())
FLUENT = {"native", "fluent"}
LABEL = {   # same names as experiments/tools/aggregate.py
    "apple-samantha": "Apple Samantha (compact)", "apple-simone-neural": "Apple Simone (neural)",
    "apple-siri-nora": "Apple Nora (Siri natural)", "apple-tingting": "Apple Tingting (compact)",
    "apple-binbin-enhanced": "Apple Binbin (enhanced)", "kokoro-af_heart": "Kokoro af\\_heart",
    "kokoro-zf_xiaoxiao-espeak": "Kokoro zf\\_xiaoxiao (eSpeak)", "kokoro-zf_xiaoxiao-misaki": "Kokoro zf\\_xiaoxiao (misaki)",
    "kokoro-zf_xiaoxiao-misaki-en": "Kokoro zf\\_xiaoxiao (misaki+en)",
    "kokoro-v11-zf_001-misaki": "Kokoro v1.1-zh zf\\_001 (misaki)",
    "omnivoice-design-16": "OmniVoice design, NFE 16", "omnivoice-design-32": "OmniVoice design, NFE 32",
    "omnivoice-clone-16": "OmniVoice clone, NFE 16", "omnivoice-clone-32": "OmniVoice clone, NFE 32",
    "low-anchor": "Low anchor (3.5 kHz low-pass)",
}


def read(paths: list[Path]) -> list[dict]:
    """All ratings as flat rows: listener, test, stimulus, rating, en_fluency, zh_fluency."""
    files = []
    for p in paths:
        files += sorted(p.glob("ratings-*.json")) + sorted(p.glob("ratings-*.csv")) if p.is_dir() else [p]
    rows, seen = [], set()
    for f in files:
        if f.suffix == ".json":
            d = json.loads(f.read_text())
            prof = d.get("profile", {})
            new = [{"listener": d["listener"], "test": r["test"], "stimulus": r["stimulus"], "rating": int(r["rating"]),
                    "en_fluency": prof.get("en_fluency", ""), "zh_fluency": prof.get("zh_fluency", "")} for r in d["ratings"]]
        else:
            with f.open(newline="") as fh:
                new = [{"listener": r["listener"], "test": r["test"], "stimulus": r["stimulus"], "rating": int(r["rating"]),
                        "en_fluency": r["en_fluency"], "zh_fluency": r["zh_fluency"]} for r in csv.DictReader(fh)]
        for r in new:     # the same listener's JSON and CSV are duplicates
            k = (r["listener"], r["stimulus"])
            if k not in seen:
                seen.add(k)
                rows.append(r)
    return rows


def screen(rows: list[dict]) -> tuple[list[dict], dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["listener"]].append(r)
    keep, why = set(), {}
    for lid, rs in by.items():
        high_anchor = sum(1 for r in rs if KEY[r["stimulus"]]["anchor"] and r["rating"] >= 4)
        if len(rs) < 10:
            why[lid] = "fewer than 10 ratings"
        elif high_anchor > 1:
            why[lid] = f"rated the low anchor 4-5 {high_anchor} times"
        else:
            keep.add(lid)
    out = []
    for r in rows:
        if r["listener"] not in keep:
            continue
        lang_ok = r["en_fluency"] in FLUENT if r["test"] == "en" else r["zh_fluency"] in FLUENT
        if lang_ok:
            out.append(r)
    return out, why


def boot(ratings_by_listener: dict[str, list[int]], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    lids = list(ratings_by_listener)
    allr = [x for v in ratings_by_listener.values() for x in v]
    if not allr:
        return float("nan"), float("nan"), float("nan")
    means = []
    for _ in range(n):
        s = []
        for lid in (rng.choice(lids) for _ in lids):
            v = ratings_by_listener[lid]
            s += [rng.choice(v) for _ in v]
        means.append(sum(s) / len(s))
    means.sort()
    return statistics.fmean(allr), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = len(args) != len(sys.argv) - 1
    paths = [Path(a) for a in args] or [HERE / "responses"]
    rows = read(paths)
    if not rows:
        raise SystemExit(f"no ratings found in {', '.join(map(str, paths))}")
    kept, dropped = screen(rows)
    cells = defaultdict(lambda: defaultdict(list))
    for r in kept:
        k = KEY[r["stimulus"]]
        cells[(k["lang"], k["system"])][r["listener"]].append(r["rating"])
    res = []
    for (lang, system), by_l in sorted(cells.items(), key=lambda kv: (["en", "zh", "mix"].index(kv[0][0]), kv[0][1])):
        m, lo, hi = boot(by_l)
        res.append({"lang": lang, "system": system, "mos": m, "lo": lo, "hi": hi,
                    "n_ratings": sum(map(len, by_l.values())), "n_listeners": len(by_l)})
    listeners = {r["listener"] for r in rows}
    print(f"{len(listeners)} listeners, {len(dropped)} dropped by screening: {dropped or '-'}")
    print(f"{'lang':4} {'system':32} {'MOS':>5} {'95% CI':>14} {'ratings':>8} {'listeners':>9}")
    for r in res:
        print(f"{r['lang']:4} {r['system']:32} {r['mos']:5.2f} [{r['lo']:.2f}, {r['hi']:.2f}] {r['n_ratings']:8d} {r['n_listeners']:9d}")
    if dry:
        return
    (HERE / "mos.json").write_text(json.dumps({"listeners": len(listeners), "dropped": dropped, "mos": res}, indent=1))
    TAB.mkdir(parents=True, exist_ok=True)
    names = {"en": "English", "zh": "Mandarin", "mix": "Code-switched"}
    with open(TAB / "mos.tex", "w") as fo:
        fo.write("\\begin{table}[t]\n\\centering\n\\caption{Naturalness MOS from the blind listening test (1--5, ITU-T P.800 ACR; "
                 f"{len(listeners) - len(dropped)} listeners after screening). 95\\% CIs from a two-level bootstrap over listeners and ratings.}}\n"
                 "\\label{tab:mos}\n\\footnotesize\n\\begin{tabular}{@{}llrr@{}}\n\\toprule\nTest & System & MOS & $n$ \\\\\n\\midrule\n")
        for r in res:
            fo.write(f"{names[r['lang']]} & {LABEL.get(r['system'], r['system'])} & {r['mos']:.2f} \\scriptsize[{r['lo']:.2f}, {r['hi']:.2f}] & {r['n_ratings']} \\\\\n")
        fo.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"wrote {HERE / 'mos.json'} and {TAB / 'mos.tex'}")


if __name__ == "__main__":
    main()
