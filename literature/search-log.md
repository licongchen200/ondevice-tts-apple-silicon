# Literature search log

Date of searches: 2026-12-13. Engines: web search (standard + extended modes), arXiv abstract pages, Hugging Face
model cards, Apple Machine Learning Research and Apple Developer pages. Every citation in `paper/references.bib`
was checked against its primary source (arXiv abstract page, model card or vendor page).

## Question 1 — Is there already a paper comparing OmniVoice, Kokoro and Apple's system TTS?

**No.** No peer-reviewed or preprint work was found that evaluates these three systems together, or that measures
Kokoro against Apple `AVSpeechSynthesizer` voices on intelligibility *and* latency on Apple Silicon Macs.

Closest prior work:

| Work | What it measures | Gap relative to this study |
|---|---|---|
| Nakajima (VoicePing), *Offline Text-to-Speech Benchmark: 18 Models Across Android and iOS*, blog, 2026-02-15 | Speed (tok/s, RTF), memory, composite score; Galaxy S10 + iPad Pro (A12X); includes Kokoro v0.19/v1.0/v1.1 and iOS `AVSpeech` | English only; **no quality, intelligibility or listening test** ("voice quality was not evaluated"); no OmniVoice; mobile not Mac |
| Kokoro Core ML ports (community model cards, e.g. `mattmireles/kokoro-coreml`) | RTF on M-series | Speed only, no quality; no comparison to Apple voices |
| OmniVoice paper (Zhu et al., arXiv:2604.00688) | WER/CER, SIM-o, UTMOS on Seed-TTS-eval etc.; RTF on NVIDIA H20 GPU | No Apple Silicon numbers; no comparison against compact on-device or OS TTS |
| Apple papers (Capes et al. 2017; Achanta et al. 2021; Jain et al. 2025) | Their own Siri / on-device neural / compact neural voices | Vendor self-evaluation; no comparison with open-weight models |
| Picovoice blog *On-device TTS Comparison: Open-source Benchmark 2026*; heyneo CPU cloning benchmark | Vendor/blog benchmarks of open models | Not peer reviewed; no Apple system voices; no Chinese |
| Paradee (arXiv:2610.06817), distilling Kokoro-82M | Kokoro as a teacher model | Not a comparison study |
| arXiv:2610.07026 (Offline AI Modules) | Offline ASR/LLM pipeline benchmarking | No TTS evaluation |

**Gap this paper fills:** a reproducible, same-device (Apple M5 Pro) comparison of three TTS paradigms — OS-integrated
(Apple unit-selection / neural / Siri voices), a compact open-weight neural model (Kokoro-82M) and a large zero-shot
open-weight model (OmniVoice, 0.8B) — measuring latency, streaming behaviour, memory, intelligibility (standard
Seed-TTS-eval protocol), predicted naturalness and speaker similarity, for **English, Mandarin and Mandarin–English
code-switching**, in the concrete use case of a local voice assistant.

## Question 2 — Background per system

* **OmniVoice** (Zhu et al., Xiaomi, arXiv:2604.00688, 2026). Single-stage discrete masked-diffusion ("diffusion
  language model") TTS; bidirectional Transformer initialised from Qwen3-0.6B; 0.8B params; 8-codebook Higgs-audio
  tokenizer at 25 Hz / 24 kHz; 32 unmasking steps, CFG 2; 600+ languages, 581k h training data. Reported Seed-TTS
  test-en WER 1.60 / SIM 0.741 / UTMOS 3.91; test-zh CER 0.84 / SIM 0.777 / UTMOS 3.11 (Table 1, v2). Apache-2.0
  code; Higgs tokenizer under Boson Higgs Audio 2 Community License (>100k annual active users needs a licence).
* **Kokoro-82M** (hexgrad, model card doi:10.57967/hf/4329; v1.0 released 2025-01-27). StyleTTS 2 + iSTFTNet,
  decoder only, 82M params, "a few hundred hours" of permissive data; 54 voices / 8 languages in v1.0. VOICES.md
  grades `af_heart` A and `zf_xiaoxiao` **D** (10–100 min of training data; total Mandarin data 1–10 h). A dedicated
  `Kokoro-82M-v1.1-zh` (2025-02-26, 103 voices) exists — noted as future work.
* **Apple system TTS.** Siri hybrid unit selection with deep MDNs (Capes et al., Interspeech 2017); on-device
  Tacotron/WaveRNN-style neural TTS, 24 kHz, ~3x faster than real time on mobile (Achanta et al., ASRU 2021);
  compact neural voices with ~15 ms latency (Jain et al., ICASSP 2025, arXiv:2501.17332); Personal Voice
  (FastSpeech2-style acoustic model + WaveRNN vocoder fine-tuned on-device; WWDC23 session 10033). Developer API:
  `AVSpeechSynthesizer.write(_:toBufferCallback:)`. Licence: Apple SLA restricts some system voices to personal,
  non-commercial use (developer-forum report; check current SLA).

## Question 3 — Evaluation methodology references

* Seed-TTS-eval (Anastassiou et al., arXiv:2406.02430): Whisper-large-v3 WER (en), Paraformer-zh CER (zh),
  WavLM-large + ECAPA-TDNN SIM-o. Models mirrored in `k2-fsa/TTS_eval_models`; data in `k2-fsa/TTS_eval_datasets`.
* UTMOS22 strong (Saeki et al., Interspeech 2022) — predicted MOS; English-trained.
* DNSMOS P.835 (Reddy et al.) — considered, not used (designed for noise suppression).
* MER for code-switching (ASRU 2019 Mandarin–English CS challenge, Shi et al., arXiv:2007.05916).
* Human listening tests: ITU-T P.800 (MOS), ITU-R BS.1534 (MUSHRA) — protocol given as future work.

## Sources consulted (URLs)

- https://arxiv.org/abs/2604.00688 , https://arxiv.org/html/2604.00688v2
- https://huggingface.co/hexgrad/Kokoro-82M , https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
- https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh
- https://machinelearning.apple.com/research/siri-voices
- https://arxiv.org/abs/2109.08710 , https://machinelearning.apple.com/research/on-device-neural-speech
- https://arxiv.org/abs/2501.17332 , https://machinelearning.apple.com/research/compact-neural-tts
- https://machinelearning.apple.com/research/personal-voice , https://developer.apple.com/videos/play/wwdc2023/10033/
- https://developer.apple.com/documentation/avfaudio/avspeechsynthesizer
- https://developer.apple.com/forums/thread/736148 , https://developer.apple.com/forums/thread/812285
- https://voiceping.net/en/blog/research-offline-tts-eval/
- https://picovoice.ai/blog/on-device-tts/ , https://heyneo.com/blog/voice-cloning-models-cpu-benchmark
- https://huggingface.co/mattmireles/kokoro-coreml
- https://arxiv.org/abs/2610.07026 , https://arxiv.org/pdf/2610.06817
- https://github.com/BytedanceSpeech/seed-tts-eval , https://arxiv.org/abs/2406.02430
- https://arxiv.org/abs/2204.02152 , https://arxiv.org/abs/2110.01763
- https://arxiv.org/pdf/2007.05916
- https://huggingface.co/k2-fsa/TTS_eval_models , https://huggingface.co/datasets/k2-fsa/TTS_eval_datasets
- https://huggingface.co/bosonai/higgs-audio-v2-tokenizer
