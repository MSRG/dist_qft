#!/usr/bin/env bash
set -euo pipefail

export XDG_CONFIG_HOME=/tmp
echo "=== Step 1: Running invariant & determinism tests ==="
uv run --env-file .env python -m partitioner_experiments.noncore_exploration.test_invariants

echo "=== Step 2: Running non-core QFT audit experiments (Exp 0, 1, 4) ==="
uv run --env-file .env python -m partitioner_experiments.noncore_exploration.run_experiments --exp audits --seed 56426435 --workers 4 --resume

echo "=== Step 3: Generating audits report ==="
uv run --env-file .env python -m partitioner_experiments.noncore_exploration.analyze_and_plot --target audits

echo "=== Done ==="
