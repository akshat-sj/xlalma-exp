#!/bin/bash
# Run the pilot: es↔pt (same-group) + hi↔ja (cross-group), 5 methods, 100 sents/dir.
# Activate your venv first, or set PYTHON to point at the right interpreter.
set -euo pipefail

PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

"$PYTHON" translate.py \
    --pairs pilot \
    --n_samples 100 \
    --batch_size 4 \
    --methods pivot single_src single_tgt composed_linear composed_ties

"$PYTHON" score.py --metrics bleu comet22
"$PYTHON" report.py
