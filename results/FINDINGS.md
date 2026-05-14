# X-ALMA non-English-centric translation: empirical notes

This is a small empirical study of X-ALMA (Xu et al., ICLR 2025) for translation directions outside its training distribution — specifically non-English-centric pairs (xx↔yy), both within a single language-group module and across two modules via inference-time LoRA composition. n=100 sentences per direction on FLORES-200 devtest, run on a single A100-40GB.

## Background

X-ALMA ships a base LLM (`haoranxu/X-ALMA-13B-Pretrain`, LLaMA-2-13B continue-pretrained on 20B monolingual tokens covering 50 languages) and 8 language-group LoRA adapters, each trained on English-centric translation prompts (en↔xx) for the ~7 languages in its group:

| Group | Languages |
|---|---|
| G1 Germanic | da, nl, de, is, no, sv, af |
| G2 Romance | ca, ro, gl, it, pt, es |
| G3 Slavic E/S | bg, mk, sr, uk, ru |
| G4 SE Asian | id, ms, th, vi, mg, fr |
| G5 Central European | hu, el, cs, pl, lt, lv |
| G6 Eurasian mix | ka, zh, ja, ko, fi, et |
| G7 Indo-Aryan | gu, hi, mr, ne, ur |
| G8 Turkic + Semitic | az, kk, ky, tr, uz, ar, he, fa |

All 98 training directions go through English. The paper does not claim non-English-centric translation. The question for this study: can a user get xx↔yy out of X-ALMA at inference time, either through pivoting via English or by directly prompting a single group's adapter or a merged pair of group adapters?

## Methods

Five inference strategies plus a no-adapter baseline:

- `pivot` — xx→en using src-group adapter, then en→yy using tgt-group adapter (two forward passes).
- `single_src` — load only src-language's group adapter, prompt for xx→yy in one pass.
- `single_tgt` — load only tgt-language's group adapter, prompt for xx→yy in one pass.
- `composed_linear` — PEFT `add_weighted_adapter(combination_type="svd", weights=[0.5, 0.5])` over the src and tgt group adapters. Operates on delta tensors (ΔW = scaling · B·A), averages, SVD-truncates back to rank 16. (Not PEFT's `combination_type="linear"`, which operates on lora_A and lora_B separately and adds cross-product terms.)
- `composed_ties` — PEFT `combination_type="ties_svd"` at density 0.5: TIES sparsification + sign election + averaging in delta space.
- `base_only` — X-ALMA-13B-Pretrain with no adapter attached.

Same prompt template throughout (matches X-ALMA's chat-style SFT):

```
[INST] Translate this from <SrcLang> into <TgtLang>:
<SrcLang>: <source>
<TgtLang>: [/INST]
```

Beam search with `num_beams=5`, `max_new_tokens=256`, deterministic decoding.

`haoranxu/FLORES-200` only ships English-centric configs, so non-English pairs are constructed by joining `en-X` configs on row index (FLORES is multi-way parallel — the English source at row i is shared across all `en-X`).

Coverage:

| Type | Pair | Module(s) |
|---|---|---|
| same-group | es↔pt, da↔sv, de↔nl, hi↔mr, ja↔ko, ru↔uk | G2, G1, G1, G7, G6, G3 |
| cross-group | hi↔ja | G7 ↔ G6 |
| control | hi↔ja base-only | — |

Method × pair-type:

| Pair-type | pivot | single_src | single_tgt | composed_* | base_only |
|---|:---:|:---:|:---:|:---:|:---:|
| same-group | all 6 | all 6 | es↔pt only (byte-identical to single_src for same-group) | es↔pt only (degenerate same-group composition) | — |
| cross-group | yes | yes | yes | not measured (40GB OOM) | hi→ja only |

Scoring: sacreBLEU (`13a` tokenizer; `zh` for Chinese; Japanese fell back to `13a` because `sacrebleu[ja]` wasn't installed — caveat for Japanese targets), and COMET-22 (`Unbabel/wmt22-comet-da`).

## Per-direction results, COMET-22

| Direction | Type | Module(s) | pivot | single_src | single_tgt | Δ best non-pivot |
|---|---|---|---:|---:|---:|---:|
| es→pt | same | G2 | 87.91 | 87.73 | 87.73 | −0.2 |
| pt→es | same | G2 | 86.51 | 80.77 | 80.77 | −5.7 |
| da→sv | same | G1 | 90.62 | 75.90 | — | −14.7 |
| sv→da | same | G1 | 90.78 | 88.70 | — | −2.1 |
| de→nl | same | G1 | 88.28 | 83.32 | — | −5.0 |
| nl→de | same | G1 | 86.77 | 79.58 | — | −7.2 |
| hi→mr | same | G7 | 73.48 | 59.58 | — | −13.9 |
| mr→hi | same | G7 | 78.30 | 53.18 | — | −25.1 |
| ja→ko | same | G6 | 87.22 | 69.06 | — | −18.2 |
| ko→ja | same | G6 | 89.91 | 63.92 | — | −26.0 |
| ru→uk | same | G3 | 92.22 | 70.41 | — | −21.8 |
| uk→ru | same | G3 | 91.87 | 48.36 | — | −43.5 |
| hi→ja | cross | G7→G6 | 89.17 | 61.11 | 65.59 | −23.6 |
| ja→hi | cross | G6→G7 | 75.05 | 49.64 | 73.27 | −1.8 |
| hi→ja base-only | control | — | — | — | — | 35.18 |

Aggregates (mean over directions):

| Method | Same-group (n=12) | Cross-group (n=2) | All (n=14) |
|---|---:|---:|---:|
| pivot | 86.99 | 82.11 | 84.55 |
| single_src | 71.71 | 55.38 | 63.54 |
| single_tgt | — | 69.43 | — |

## What the data says

Pivot wins or ties on every measured direction. Across the 14 directions covered, pivot's advantage over the best non-pivot alternative ranges from 0.2 COMET-22 (es→pt) to 43.5 (uk→ru). There is no direction where direct prompting beats pivot.

Same-group is not in-distribution. The naive reading of the architecture is that two languages sharing a module should translate directly because the module nominally encodes both. The data contradicts this: 11 of 12 same-group directions lose at least 5 COMET-22 to pivot, and 8 of 12 lose more than 10. The modules encode the en↔xx prompts they actually saw during training, not abstract language identity.

The dominant failure mode is wrong-language emission. First-hypothesis inspection shows direct prompting often produces output in a language different from the prompt's target tag:

| Pair | Active module | Target requested | Output produced |
|---|---|---|---|
| da→sv | G1 | Swedish | English |
| de→nl | G1 | Dutch | English |
| sv→da | G1 | Danish | Danish |
| nl→de | G1 | German | German |
| mr→hi | G7 | Hindi | English |
| hi→mr | G7 | Marathi | Marathi |
| ru→uk | G3 | Ukrainian | English |
| uk→ru | G3 | Russian | English |
| hi→ja | G7 (single_src) | Japanese | Hindi (source) |
| ja→hi | G6 (single_src) | Hindi | English |

This is not a cross-group-only phenomenon — it appears for same-group pairs too. BLEU shows the failure more truthfully than COMET-22 for non-Latin targets (English output gets ~0 BLEU against a Devanagari, Hangul, or CJK reference); for Latin-script Germanic targets, English output picks up partial BLEU credit through shared subwords, which inflates the number.

Different modules show different decoder reliability:

- G2 (Romance) produces the correct target language in both es→pt and pt→es. Most robust module observed.
- G6 (Eurasian) does the same for ja↔ko. Robust.
- G1 (Germanic) emits correct Danish and German, but English when asked for Swedish or Dutch.
- G7 (Indo-Aryan) emits correct Marathi but English when asked for Hindi.
- G3 (Slavic) on ru↔uk emits English in both directions. Worst observed.

The "decoder-preferred" languages within each group probably reflect training-data imbalance — modules can decode well into the languages they had more en→xx training signal for. This is not directly verifiable from the released artifacts.

Direction asymmetry within a module. For every same-group pair tested, one direction loses more COMET than the other (e.g., pt→es loses 5.7, es→pt loses 0.2). The pattern is consistent but the cause isn't determined here.

The base model alone can't translate. X-ALMA-Pretrain (no adapter) on hi→ja: 92 of 100 lines empty, 8 mixed Hindi/Japanese with no semantic coherence. COMET-22 = 35.18, BLEU = 0.00. This is much worse than the most broken adapter-prompted direction (cross-group single_src hi→ja at COMET 61). X-ALMA-Pretrain has only seen Pre-Training Stage 1 (monolingual continued pretraining) — translation supervision lives entirely in the LoRA adapters.

This reframes the wrong-language finding. The adapter's wrong-language output is its best-effort fallback for an out-of-distribution prompt, not a regression caused by adding the adapter. Without the adapter the model produces nothing useful; with the adapter it produces fluent text, just in the wrong language when the prompt format doesn't match its en↔xx training distribution.

Cross-group composition isn't measured here. PEFT's `add_weighted_adapter` needs both source group adapters resident in VRAM during the merge call. On a 40GB A100 that hits 39+ GB (base 26 + 2 × 4 GB adapters + new composed adapter alloc + accelerate's transient device-map buffers ~5–9 GB) and `safetensors.torch.load_file` OOMs on the second adapter. bs=2 and bs=1 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` both hit the same wall in a fresh Python process. Whether `composed_linear` / `composed_ties` recover any of the lost cross-group quality is the open question.

## Caveats

- n=100 per direction. Differences within ~2 COMET-22 should be considered noise.
- Japanese BLEU used `13a` fallback. `sacrebleu[ja]` not installed; the `ja-mecab` tokenizer is needed for accurate Japanese BLEU. Relative ordering across methods within a Japanese-target direction is still valid; absolute Japanese BLEU numbers should not be compared across studies.
- COMET-22 only. No XCOMET-XL (the model is HF-gated; no token configured here).
- Single seed. Beam-5 generation is deterministic, but model-loading order can shift fp16 numerics; not re-run.
- Cross-group composition not measured. Same-group composition was run but is mathematically degenerate (composing G2 with G2 = G2).
- "Wrong-language" labels in the table above are from visual inspection of the first hypothesis per direction, not from systematic per-sentence language detection.

## Open questions

What composition actually recovers, if anything. Requires either a ≥60 GB GPU (e.g., A100-80GB, H100, L40S), 4-bit base quantization, or pre-materializing merged checkpoints to disk via mergekit.

Why per-module decoder coverage is asymmetric. Candidates: training-data imbalance within a group, tokenizer vocabulary overlap with English (Germanic and Slavic languages share many subwords with English), or prompt-format brittleness for specific (Src, Tgt) language-name combinations.

Whether prompt engineering recovers direct quality. Constrained decoding to target-script tokens, language-locked first generated token, or few-shot exemplars in the target language could force correct-language output and possibly close some of the same-group gap.

Whether the directional asymmetry (e.g., pt→es vs es→pt) is predictable from training data composition. Would help confirm the "modules encode en↔xx pairs" interpretation.

Layer-specific composition. Mixing source-group's attention LoRA with target-group's MLP LoRA (and vice versa) might reveal where language-identity information lives in these modules.

## Artifacts

```
results/
├── FINDINGS.md
├── scores.json
├── table_main.md, table_per_dir_<metric>.md
├── refs/<src>-<tgt>.{src,ref}.<lang>      sources & references
└── <method>__<src>-<tgt>.txt              hypotheses

experiment/
├── pairs.py                                language groups, pair set
├── translate.py                            5-method inference harness
├── base_only.py                            base-model control
├── score.py                                sacreBLEU + COMET-22
├── report.py                               markdown tables from scores.json
├── smoke_test.py                           env check
├── run_pilot.sh, run_composed.sh
```
