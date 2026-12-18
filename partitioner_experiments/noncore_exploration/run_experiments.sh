#!/usr/bin/env bash
set -euo pipefail

export XDG_CONFIG_HOME=/tmp
export MPLCONFIGDIR=/tmp
SEEDS="${SEEDS:-56426435,123456,987654,246810,135791}"
WORKERS="${WORKERS:-12}"

echo "=== Step 1: Running multi-seed non-core QFT scaling & mechanism experiments (Exp 2 & 3) ==="
echo "Seeds: ${SEEDS} | Workers: ${WORKERS}"
uv run --env-file .env python -m partitioner_experiments.noncore_exploration.run_experiments \
  --exp main \
  --seeds "${SEEDS}" \
  --extract-timeout 180 \
  --workers "${WORKERS}" \
  --resume

echo "=== Step 2: Generating main plots and report (mean & min across runs) ==="
uv run --env-file .env python -m partitioner_experiments.noncore_exploration.analyze_and_plot --target main

echo "=== Done ==="
