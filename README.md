# X-ALMA non-English-centric translation

Inference-time probe of X-ALMA (Xu et al., ICLR 2025) on xx↔yy directions it wasn't trained on. Write-up: [`results/FINDINGS.md`](results/FINDINGS.md).

## Setup

```bash
python3.10 -m venv xalma-env
source xalma-env/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install \
    transformers==4.51.1 \
    peft==0.13.0 \
    accelerate==0.34.2 \
    'trl<0.12' \
    sentencepiece sacrebleu datasets evaluate einops jsonlines \
    unbabel-comet
```

Tested with `torch==2.11.0+cu130` on a single A100-40GB.

Smoke test (downloads base + Group 2 adapter, runs one en→es):

```bash
python experiment/smoke_test.py
```

## Run

```bash
python experiment/translate.py --pairs pilot_same --n_samples 100 --batch_size 2 \
    --methods pivot single_src
python experiment/score.py --metrics bleu comet22
python experiment/report.py
```

`--pairs`: `pilot_same`, `pilot_cross`, `pilot`, `more_same`, `all`.
`--methods`: any of `pivot single_src single_tgt composed_linear composed_ties`.
Results go to `./results/`; override with `XALMA_RESULTS_DIR=/path`.

Convenience wrappers: `experiment/run_pilot.sh`, `experiment/run_composed.sh`.

Base-model control (no adapter):

```bash
python experiment/base_only.py --directions hi-ja
```

## VRAM

On 40 GB:

- Same-group, one adapter: `bs=4` fits.
- Cross-group `pivot`/`single_*` (lazy adapter swap, one resident at a time): `bs=2` fits.
- Cross-group `composed_*` (two adapters resident for the merge): OOM at `bs=1`. Needs ≥60 GB, base 4-bit quantization, or pre-materialized merged checkpoints via mergekit.

## Layout

```
experiment/
  pairs.py          group defs and pair sets
  translate.py      5-method inference harness
  base_only.py      base-model control
  score.py          sacreBLEU + COMET-22
  report.py         tables from scores.json
  smoke_test.py
  run_pilot.sh, run_composed.sh
results/
  FINDINGS.md
  scores.json
  table_main.md, table_per_dir_<metric>.md
  refs/<src>-<tgt>.{src,ref}.<lang>
  <method>__<src>-<tgt>.txt
```

