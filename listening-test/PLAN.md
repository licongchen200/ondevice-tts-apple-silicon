# Listening test plan

The paper's quality results rest on automatic proxies (ASR error rate, UTMOS). This test adds human judgements on
the audio that is already generated (`experiments/results/raw/`), so no new synthesis is needed.

## Questions

1. **Naturalness.** Do listeners rank the systems the way UTMOS does, including for Mandarin, where UTMOS is out of domain?
2. **Intelligibility of technical terms.** Can listeners write down the English terms in code-switched sentences
   ("pull request", "GitHub", "review"), and does that agree with the ASR error rate?
3. **Voice consistency.** Does OmniVoice voice design sound like the same speaker from one sentence to the next? (Discussion §V
   leaves this open.)

## Tests

| Test | Method | Listeners | Stimuli |
|---|---|---|---|
| A. Naturalness, English | MOS, absolute category rating 1–5 (ITU-T P.800) | English speakers | B1-en + B2-en: Samantha, Simone, Nora, Kokoro af_heart, OmniVoice design-16/32, clone-16/32, human recording (B1 only) |
| B. Naturalness, Mandarin | MOS 1–5 | Native Mandarin speakers | B1-zh + B2-zh: Tingting, Kokoro (eSpeak, misaki), OmniVoice design/clone, human recording (B1 only) |
| C. Code-switching intelligibility | Transcription: listener types what they heard, then rates 1–5 | Bilingual English–Mandarin speakers | All 20 B2-mix items |
| D. Speaker consistency | Same/different speaker, pairs of clips from one system | Any | OmniVoice design vs clone, Kokoro, Apple: 10 pairs each |

Recommended scale for a first round: 20 utterances per language per system, about 20–30 listeners per test,
each listener rating about 60–80 clips (15–20 minutes). Every clip should get at least 8 ratings.

## Controls

- **Loudness.** Normalise every clip to −23 LUFS (EBU R128) before the test; the paper's clips differ in level.
- **Blind and randomised.** Systems hidden behind random IDs; presentation order randomised per listener; Latin-square
  assignment so each listener hears each sentence from only one system in tests A–B.
- **Anchors.** The human recording (Seed-TTS-eval, B1) is the high anchor. A deliberately degraded clip
  (for example 4 kHz low-pass) is the low anchor and a screening check.
- **Screening.** Headphones required; a short audio check at the start; drop listeners who rate the low anchor ≥ 4
  or the human recording ≤ 2 more than once.
- **Native language.** Record each listener's languages and fluency; tests B and C need native or fluent Mandarin speakers.

## Analysis

- MOS per system with 95% confidence intervals (bootstrap over listeners and items).
- Pairwise differences with a linear mixed model (random intercepts for listener and item), Holm-corrected.
- Test C: term-level accuracy per system; correlation of human error with ASR CER/MER (Spearman).
- Correlation of MOS with UTMOS per language, to show where the proxy holds and where it doesn't (Mandarin).

## Ethics and data

- Anonymous: collect no names or emails; listener IDs are random.
- Short consent text at the start (purpose, about 20 minutes, voluntary, can stop anytime, anonymous results published).
- If you recruit paid listeners (for example Prolific), pay at least the platform's fair-pay minimum.
- Release the anonymised ratings with the audio, alongside the paper.

## Paper changes after the test

- Replace "No listening test" in `sections/limitations.tex` with the test description and its limits.
- Add a results subsection and table (MOS ± CI, test C term accuracy, MOS–UTMOS correlation).
- Update the abstract, the discussion's guidance table and the conclusion.
