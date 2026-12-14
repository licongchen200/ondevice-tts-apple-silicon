"""Aggregate raw timing + metric files into paper tables (LaTeX), figures (PDF) and summary.json.

    .venv/bin/python tools/aggregate.py
"""
from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent / "paper"
TAB, FIG = PAPER / "tables", PAPER / "figures"
TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)

LABEL = {
    "ground-truth": "Human recording",
    "apple-samantha": "Apple Samantha (compact)",
    "apple-simone-neural": "Apple Simone (neural)",
    "apple-siri-nora": "Apple Nora (Siri natural)",
    "apple-tingting": "Apple Tingting (compact)",
    "apple-binbin-enhanced": "Apple Binbin (enhanced)",
    "kokoro-af_heart": "Kokoro af\\_heart",
    "kokoro-zf_xiaoxiao-espeak": "Kokoro zf\\_xiaoxiao (eSpeak)",
    "kokoro-zf_xiaoxiao-misaki": "Kokoro zf\\_xiaoxiao (misaki)",
    "kokoro-zf_xiaoxiao-misaki-en": "Kokoro zf\\_xiaoxiao (misaki+en)",
    "kokoro-v11-zf_001-misaki": "Kokoro v1.1-zh zf\\_001 (misaki)",
    "omnivoice-design-16": "OmniVoice design, NFE 16",
    "omnivoice-design-32": "OmniVoice design, NFE 32",
    "omnivoice-clone-16": "OmniVoice clone, NFE 16",
    "omnivoice-clone-32": "OmniVoice clone, NFE 32",
}
ORDER = list(LABEL)
FAMILY = lambda s: "human" if s == "ground-truth" else s.split("-")[0]


def plain(s: str) -> str:
    return LABEL[s].replace("\\_", "_")


def boot_ci(x, stat=np.mean, n=10000):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    idx = RNG.integers(0, len(x), (n, len(x)))
    bs = stat(x[idx], axis=1)
    return stat(x), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def load(kind: str, bench: str) -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "results" / kind / bench).glob("*.jsonl")):
        rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


items = {b: pd.DataFrame([json.loads(l) for l in (ROOT / f"items/{n}").read_text().splitlines()])
         for b, n in (("b1", "b1_seedtts.jsonl"), ("b2", "b2_assistant.jsonl"))}
summary: dict = {}

# ------------------------------------------------------------------------------------------------ latency (B2)
# Timing comes from ONE session (run_timing.sh): every system back to back, ROUNDS passes x REPS runs per utterance.
# The latest results/timing/<session>/ is used (or TIMING_SESSION=<name>). Runs of all rounds are pooled per utterance.
import os  # noqa: E402
TIMING = ROOT / "results/timing"
SESSION = TIMING / os.environ["TIMING_SESSION"] if os.environ.get("TIMING_SESSION") else sorted(
    d for d in TIMING.iterdir() if d.is_dir() and (d / "session.txt").exists())[-1]
rounds = []
for rd in sorted(SESSION.glob("r[0-9]*")):
    for fj in sorted(rd.glob("*.jsonl")):
        for l in fj.read_text().splitlines():
            if l.strip():
                rounds.append({**json.loads(l), "round": int(rd.name[1:])})
rounds = pd.DataFrame(rounds)
agg = {"ttfa_s": lambda v: sum(v, []), "total_s": lambda v: sum(v, []), "cpu_s": lambda v: sum(v, []),
       "audio_s": "first", "cold_s": lambda v: list(v), "round": "nunique"}
for col in ("peak_rss_mb", "mps_driver_mb"):
    if col in rounds:
        agg[col] = "max"
raw = rounds.groupby(["system", "id"], as_index=False).agg(agg).merge(items["b2"][["id", "lang", "cat", "text"]], on="id")
raw["ttfa_med"] = raw["ttfa_s"].apply(np.median)
raw["total_med"] = raw["total_s"].apply(np.median)
raw["rtf"] = raw["total_med"] / raw["audio_s"]
raw["cpu_med"] = raw["cpu_s"].apply(np.median)
raw["cv"] = raw["total_s"].apply(lambda v: np.std(v) / np.mean(v) if np.mean(v) > 0 else np.nan)
rounds["ttfa_med"] = rounds["ttfa_s"].apply(np.median)
LOADS = pd.read_csv(SESSION / "load.tsv", sep="\t", names=["time", "what", "when", "load1"])
summary["timing_session"] = {"session": SESSION.name, "info": (SESSION / "session.txt").read_text().strip().splitlines(),
                             "load1_median": float(LOADS.load1.median()), "load1_min": float(LOADS.load1.min()),
                             "load1_max": float(LOADS.load1.max()), "load1_first": float(LOADS.load1.iloc[0]),
                             "load1_last": float(LOADS.load1.iloc[-1]), "n_runs_per_utterance": int(raw.ttfa_s.apply(len).median())}
lat_rows = []
for s in [x for x in ORDER if x in set(raw.system)]:
    d = raw[raw.system == s]
    per_round = rounds[rounds.system == s].groupby("round").ttfa_med.median()
    r = {"system": s,
         "ttfa_ms_med": 1000 * d.ttfa_med.median(), "ttfa_ms_p10": 1000 * d.ttfa_med.quantile(0.1),
         "ttfa_ms_p90": 1000 * d.ttfa_med.quantile(0.9),
         "round_ttfa_ms": [1000 * float(v) for v in per_round],
         "round_spread_pct": 100 * float((per_round.max() - per_round.min()) / per_round.median()) if len(per_round) > 1 else np.nan,
         "run_cv_pct": 100 * float(d.cv.median()),
         "total_ms_med": 1000 * d.total_med.median(),
         "rtf_med": d.rtf.median(), "rtf_p90": d.rtf.quantile(0.9),
         "cpu_over_audio": (d.cpu_med / d.audio_s).median(),
         "cold_s": float(np.median(d.cold_s.iloc[0])), "cold_s_rounds": [float(v) for v in d.cold_s.iloc[0]],
         "peak_rss_gb": float(d.peak_rss_mb.max()) / 1000 if "peak_rss_mb" in d and d.peak_rss_mb.notna().any() else np.nan,
         "mps_gb": float(d.mps_driver_mb.max()) / 1000 if "mps_driver_mb" in d and d.mps_driver_mb.notna().any() else np.nan,
         "n": len(d)}
    # speed-vs-length slope: seconds of compute per second of audio (OLS) and intercept
    A = np.vstack([d.audio_s, np.ones(len(d))]).T
    r["slope"], r["intercept_ms"] = np.linalg.lstsq(A, d.total_med, rcond=None)[0]
    r["intercept_ms"] *= 1000
    lat_rows.append(r)
lat = pd.DataFrame(lat_rows)
APPLE_MEM = {}   # MB, peak of the speech audio-unit extension (tools/apple_service_mem.sh)
for line in (SESSION / "apple_service_mem.tsv").read_text().splitlines():
    tag, proc, before, peak = line.split("\t")
    if int(peak) > int(before):                  # the extension that actually did the work
        APPLE_MEM[tag] = int(peak)
lat["service_mem_mb"] = lat.system.map(APPLE_MEM)
summary["latency_b2"] = lat.to_dict("records")


def f(x, nd=0, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x * (100 if pct else 1):.{nd}f}"


with open(TAB / "latency.tex", "w") as fo:
    ts = summary["timing_session"]
    fo.write("\\begin{table*}[t]\n\\centering\n\\caption{Efficiency on the assistant corpus (B2), all systems timed in one session, back to back "
             f"({ts['n_runs_per_utterance']} runs per utterance: two passes over all systems, three runs each; background load in \\S\\ref{{sec:res_eff}}). "
             "Medians over utterances of the per-utterance median; p10--p90: 10th--90th percentile of TTFA over utterances. "
             "TTFA: time to first audio (streaming only for Apple). RTF: synthesis time / audio duration. "
             "CPU/audio: process CPU-seconds per second of audio (not measured for Apple, whose synthesis runs out of process). Fixed: intercept of a linear fit of synthesis time on audio duration. "
             "Cold: Kokoro and OmniVoice from process creation to first audio (imports, model load, first call); Apple from the first request to its completion (service launch and voice load). "
             "RSS: peak resident memory of the synthesis process; $^\\ast$Apple: peak of the speech audio-unit extension (MauiAUSP or SiriAUSP). "
             "Metal: peak Metal driver allocation (unified memory; may overlap with RSS). "
             "CV: median coefficient of variation of synthesis time over an utterance's runs. "
             "$\\Delta$: difference between the two passes' median TTFA, relative to the overall median.}\n"
             "\\label{tab:latency}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lrrrrrrrrrrr@{}}\n\\toprule\n"
             "System & TTFA ms & p10--p90 & RTF & RTF p90 & CPU/audio & Fixed ms & Cold s & RSS GB & Metal GB & CV \\% & $\\Delta$ \\% \\\\\n\\midrule\n")
    for r in lat.itertuples():
        apple = r.system.startswith("apple")
        mem = f"{APPLE_MEM[r.system] / 1000:.2f}$^\\ast$" if apple else f(r.peak_rss_gb, 2)
        metal = f(r.mps_gb, 1)
        cpu = "--" if apple else f(r.cpu_over_audio, 2)
        fo.write(f"{LABEL[r.system]} & {f(r.ttfa_ms_med)} & {f(r.ttfa_ms_p10)}--{f(r.ttfa_ms_p90)} & {f(r.rtf_med, 3)} & {f(r.rtf_p90, 3)} & "
                 f"{cpu} & {f(r.intercept_ms)} & {f(r.cold_s, 1)} & {mem} & {metal} & {f(r.run_cv_pct, 1)} & {f(r.round_spread_pct, 1)} \\\\\n")
    fo.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ------------------------------------------------------------------------------------------------ quality


def quality(bench: str) -> pd.DataFrame:
    m = load("metrics", bench)
    if m.empty:
        return m
    m = m.merge(items[bench][["id", "text"]], on="id")
    if bench == "b1":   # B1 Mandarin has no Latin script, so misaki+en is identical to misaki by construction
        m = m[m.system != "kokoro-zf_xiaoxiao-misaki-en"]
    m["er_raw"] = m["er"]
    if bench == "b2":   # cap per-utterance error at 100% (one ASR hallucination loop would otherwise dominate a mean)
        m["er"] = m["er"].clip(upper=1.0)
    return m


def consistency(bench: str, s: str, lang: str, ids) -> float:
    p = ROOT / "results/metrics" / bench / f"{s}.npz"
    if not p.exists():
        return np.nan
    e = np.load(p)
    v = [e[i] for i in ids if i in e]
    if len(v) < 2:
        return np.nan
    return float(np.mean([np.dot(a, b) for a, b in combinations(v, 2)]))


def cell(x, nd=2, pct=False):
    m, lo, hi = boot_ci(x)
    if np.isnan(m):
        return "--"
    k = 100 if pct else 1
    return f"{m * k:.{nd}f} \\scriptsize[{lo * k:.{nd}f}, {hi * k:.{nd}f}]"


for bench in ("b1", "b2"):
    q = quality(bench)
    if q.empty:
        continue
    out = []
    for s in [x for x in ORDER if x in set(q.system)]:
        for lang in ("en", "zh", "mix"):
            d = q[(q.system == s) & (q.lang == lang)]
            if d.empty:
                continue
            r = {"system": s, "lang": lang, "n": len(d)}
            for k in ("er", "utmos", "sim_ref"):
                r[k], r[k + "_lo"], r[k + "_hi"] = boot_ci(d[k])
            if "er_whisper" in d:
                r["er_whisper"] = boot_ci(d["er_whisper"])[0]
            r["consistency"] = consistency(bench, s, lang, list(d.id))
            r["clip_pct"] = d.clip_pct.mean()
            r["max_pause_s"] = d.max_pause_s.median()
            r["catastrophic_pct"] = float((d.er > 0.5).mean() * 100)
            r["er_uncapped"] = float(d.er_raw.mean())
            if bench == "b2":
                for cat in ("short", "medium", "long", "hard"):
                    dc = d[d.cat == cat]
                    if len(dc):
                        r[f"er_{cat}"] = dc.er.mean()
                r["rate"] = float((d.n_words / d.dur_s).median()) if lang == "en" else float((d.n_chars / d.dur_s).median())
            out.append(r)
    df = pd.DataFrame(out)
    summary[f"quality_{bench}"] = df.to_dict("records")

    # LaTeX table
    langs = ["en", "zh"] if bench == "b1" else ["en", "zh", "mix"]
    erlab = {"en": "WER", "zh": "CER", "mix": "MER"}
    cap = ("Intelligibility and predicted quality on the Seed-TTS-eval subset (B1, 100 utterances per language; standard "
           "Seed-TTS-eval scoring). Error rates in \\%, means with 95\\% bootstrap CIs. SIM-o is the similarity to the item's voice "
           "prompt; it is only meaningful for voice cloning (fixed-voice systems give the chance level)."
           if bench == "b1" else
           "Intelligibility and predicted quality on the assistant corpus (B2; normalised scoring, see \\S\\ref{sec:method}). "
           "Error rates in \\%. Cons.: mean pairwise speaker similarity between a system's own outputs (voice consistency). "
           "Hard: error rate on the normalisation-heavy items only. ER$_\\mathrm{W}$: MER of code-switched items with Whisper-large-v3 instead of Paraformer. "
           "Per-utterance error is capped at 100\\% (affects one item, see text). SIM-o (to the fixed reference) only for cloning.")
    with open(TAB / f"quality_{bench}.tex", "w") as fo:
        fo.write(f"\\begin{{table*}}[t]\n\\centering\n\\caption{{{cap}}}\n\\label{{tab:quality_{bench}}}\n\\footnotesize\n")
        if bench == "b1":
            fo.write("\\begin{tabular}{@{}lllllll@{}}\n\\toprule\n & \\multicolumn{3}{c}{English (test-en)} & \\multicolumn{3}{c}{Mandarin (test-zh)}\\\\\n"
                     "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nSystem & WER$\\downarrow$ & UTMOS$\\uparrow$ & SIM-o$\\uparrow$ & CER$\\downarrow$ & UTMOS$\\uparrow$ & SIM-o$\\uparrow$\\\\\n\\midrule\n")
            for s in [x for x in ORDER if x in set(q.system)]:
                cells = []
                for lang in langs:
                    d = q[(q.system == s) & (q.lang == lang)]
                    cells += [cell(d.er, 2, True), cell(d.utmos, 2), cell(d.sim_ref, 3)] if len(d) else ["", "", ""]
                fo.write(f"{LABEL[s]} & " + " & ".join(cells) + " \\\\\n")
        else:
            fo.write("\\begin{tabular}{@{}llllrrrl@{}}\n\\toprule\nSystem & Lang & ER$\\downarrow$ & UTMOS$\\uparrow$ & Hard ER & ER$_\\mathrm{W}$ & Cons.$\\uparrow$ & SIM-o$\\uparrow$\\\\\n\\midrule\n")
            for s in [x for x in ORDER if x in set(q.system)]:
                for lang in langs:
                    d = q[(q.system == s) & (q.lang == lang)]
                    if d.empty:
                        continue
                    hard = d[d.cat == "hard"].er.mean() if (d.cat == "hard").any() else np.nan
                    sim = cell(d.sim_ref, 3) if "clone" in s else "--"
                    erw = f(d.er_whisper.clip(upper=1.0).mean(), 1, True) if lang == "mix" else ""
                    fo.write(f"{LABEL[s]} & {erlab[lang]} & {cell(d.er, 1, True)} & {cell(d.utmos, 2)} & {f(hard, 1, True)} & {erw} & "
                             f"{f(consistency(bench, s, lang, list(d.id)), 3)} & {sim} \\\\\n")
                fo.write("\\addlinespace[2pt]\n")
        fo.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # worst items for qualitative error analysis
    worst = q.sort_values("er", ascending=False).groupby("system").head(5)
    worst[["system", "id", "lang", "er", "text", "hyp"]].to_csv(ROOT / f"results/worst_{bench}.csv", index=False)

(ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2, default=float, ensure_ascii=False))

# ------------------------------------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"apple": "#257de0", "kokoro": "#f47230", "omnivoice": "#00b894", "human": "#666666"}   # validated slots 1-3
MARK = {"apple-samantha": "o", "apple-simone-neural": "s", "apple-siri-nora": "D", "apple-tingting": "v", "apple-binbin-enhanced": "^",
        "kokoro-af_heart": "o", "kokoro-zf_xiaoxiao-espeak": "v", "kokoro-zf_xiaoxiao-misaki": "s", "kokoro-zf_xiaoxiao-misaki-en": "D", "kokoro-v11-zf_001-misaki": "^",
        "omnivoice-design-16": "o", "omnivoice-design-32": "s", "omnivoice-clone-16": "^", "omnivoice-clone-32": "D"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})

q2 = quality("b2")


def place_labels(ax, pts, dx_pt=6, gap_pt=7.5):
    """Direct labels to the right of each point, pushed apart vertically (separately for the fast and slow groups)."""
    fig = ax.figure
    fig.canvas.draw()
    tr, k = ax.transData, fig.dpi / 72
    for group in ([p for p in pts if p[0] < 300], [p for p in pts if p[0] >= 300]):
        if not group:
            continue
        disp = [tr.transform((x, y)) for x, y, _ in group]
        order = sorted(range(len(group)), key=lambda i: disp[i][1])
        ys = [disp[i][1] for i in order]
        for j in range(1, len(ys)):
            ys[j] = max(ys[j], ys[j - 1] + gap_pt * k)
        top = ax.get_window_extent().y1 - 4 * k
        if ys and ys[-1] > top:                       # shift the stack down if it overflows the axes
            ys = [y - (ys[-1] - top) for y in ys]
            for j in range(len(ys) - 2, -1, -1):
                ys[j] = min(ys[j], ys[j + 1] - gap_pt * k)
        for j, i in enumerate(order):
            x, y, text = group[i]
            px, py = disp[i]
            lx, ly = tr.inverted().transform((px + dx_pt * k, ys[j]))
            moved = abs(ys[j] - py) > 2 * k
            ax.annotate(text, xy=(x, y), xytext=(lx, ly), textcoords="data", fontsize=5.6, color="#333333", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#aaaaaa", shrinkA=0, shrinkB=2) if moved else None)


if not q2.empty:
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    systems = [x for x in ORDER if x in set(q2.system)]
    ypos = {s: i for i, s in enumerate(reversed(systems))}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.9), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    # panel 0: time to first audio, median with p10-p90 range over utterances (all languages)
    ax = axes[0]
    for s in systems:
        dl = raw[raw.system == s]
        v = 1000 * dl.ttfa_med
        ax.plot([v.quantile(0.1), v.quantile(0.9)], [ypos[s]] * 2, color=COL[FAMILY(s)], lw=1.2, alpha=0.45)
        ax.scatter(v.median(), ypos[s], s=24, marker=MARK[s], color=COL[FAMILY(s)], edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(3, 8000)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("Time to first audio (ms)", fontsize=7.5)
    ax.set_xlabel("median, p10-p90", fontsize=6.5)
    # panels 1-3: error rate with 95% bootstrap CI
    for ax, lang, title in zip(axes[1:], ("en", "zh", "mix"), ("English WER (%)", "Mandarin CER (%)", "Code-switched MER (%)")):
        for s in systems:
            d = q2[(q2.system == s) & (q2.lang == lang)]
            if d.empty:
                continue
            m, lo, hi = (max(100 * v, 0.2) for v in boot_ci(d.er))
            ax.plot([lo, hi], [ypos[s]] * 2, color=COL[FAMILY(s)], lw=1.2, alpha=0.45)
            ax.scatter(m, ypos[s], s=24, marker=MARK[s], color=COL[FAMILY(s)], edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(0.2, 120)
        ax.xaxis.set_major_locator(FixedLocator([0.5, 2, 10, 50]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("mean, 95% CI", fontsize=6.5)
    axes[0].set_yticks([ypos[s] for s in systems])
    axes[0].set_yticklabels([plain(s) for s in systems], fontsize=6.5)
    axes[0].set_ylim(-0.6, len(systems) - 0.4)
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=6.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "latency_vs_error.pdf", bbox_inches="tight")
    plt.close(fig)

# synthesis time vs audio duration (all B2 utterances), one panel per family; Apple also shows first-audio time
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), sharey=True)
for ax, fam in zip(axes, ("apple", "kokoro", "omnivoice")):
    for s in [x for x in ORDER if x in set(raw.system) and FAMILY(x) == fam]:
        d = raw[raw.system == s]
        ax.scatter(d.audio_s, d.total_med, s=10, marker=MARK[s], color=COL[fam], alpha=0.8, edgecolor="none",
                   label=plain(s).split(" ", 1)[1])
        if fam == "apple":
            ax.scatter(d.audio_s, d.ttfa_med, s=10, marker=MARK[s], facecolor="none", edgecolor=COL[fam], linewidth=0.6)
    xs = np.linspace(0.5, 14, 50)
    ax.plot(xs, xs, color="#999999", lw=1, ls="--")
    ax.text(14, 14, " real time", fontsize=6, color="#666666", va="center", ha="left", clip_on=False)
    ax.set_yscale("log"); ax.set_ylim(3e-3, 30); ax.set_xlim(0, 14.5)
    ax.set_title({"apple": "Apple system TTS", "kokoro": "Kokoro-82M", "omnivoice": "OmniVoice"}[fam], fontsize=8)
    ax.set_xlabel("Audio duration (s)")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handletextpad=0.1,
              columnspacing=0.8, markerscale=1.4)
axes[0].set_ylabel("Time (s, log)")
axes[0].text(0.4, 12, "filled: complete\nopen: first audio", fontsize=5.5, color="#666666")
fig.tight_layout()
fig.savefig(FIG / "time_vs_duration.pdf", bbox_inches="tight")
plt.close(fig)
print("tables:", sorted(p.name for p in TAB.glob("*.tex")), "figures:", sorted(p.name for p in FIG.glob("*.pdf")))
