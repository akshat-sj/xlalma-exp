#!/bin/bash
# Fresh-process-per-method wrapper for composed_linear and composed_ties on the
# cross-group pilot (hi↔ja). Each method runs in its own Python invocation so
# CUDA state starts clean.
#
# Note: on a 40 GB A100 the merge step still OOMs because base + 2 group adapters
# don't fit alongside accelerate's transient device-map buffers. Recommended
# environment: a single GPU with ≥60 GB VRAM (A100-80GB, H100, L40S with care).
set -euo pipefail

PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

for method in composed_linear composed_ties; do
  echo
  echo "=========================================="
  echo " METHOD: $method"
  echo "=========================================="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONUNBUFFERED=1 \
  HF_HUB_ENABLE_HF_TRANSFER=0 \
    "$PYTHON" translate.py \
      --pairs pilot_cross \
      --n_samples 100 \
      --batch_size 1 \
      --methods "$method"
done

"$PYTHON" score.py --metrics bleu comet22
"$PYTHON" report.py
