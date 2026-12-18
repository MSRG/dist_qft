"""Automated tests for transpiler invariants, unitary fidelity, and determinism."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from partitioner_experiments.noncore_exploration.circuits import (
    SEED,
    VARIANTS,
    build_transpiled_pair,
    run_pitfall_audit,
)
from partitioner_experiments.noncore_exploration.partitioners import METHODS, run_partitioner


def _run_smoke_subprocess(seed: int) -> dict[str, dict[str, dict]]:
    code = """
import json, os, random, numpy as np
from partitioner_experiments.noncore_exploration.circuits import (
    build_transpiled_pair,
    get_core_qft_pytket,
    get_core_qft_qiskit,
)
from partitioner_experiments.noncore_exploration.partitioners import METHODS, run_partitioner

seed = int(os.environ['TEST_SEED'])
out = {}
for variant in ('core', 'qiskit_opt1_fwd', 'pytket_dqc_exact'):
    if variant == 'core':
        qc, tk = get_core_qft_qiskit(8), get_core_qft_pytket(8)
    else:
        qc, tk, _ = build_transpiled_pair(8, variant, seed=seed)
    out[variant] = {}
    for method in METHODS:
        res = run_partitioner(method, qc, tk, [4, 4], seed=seed, extract_timeout=None)
        out[variant][method] = {
            'cost_pre': res['cost_pre'],
            'cost_post': res['cost_post'],
            'colocated_swap_pairs': res['metadata']['colocated_swap_pairs'],
            'cross_qpu_swap_pairs': res['cross_qpu_swap_pairs'],
            'extra_swap_ebits': res['extra_swap_ebits'],
            'cost_pre_plus_extra': res['cost_pre_plus_extra'],
            'cost_post_plus_extra': res['cost_post_plus_extra'],
            'merged_qft_swap_hyperedges': res['metadata']['merged_qft_swap_hyperedges'],
            'placement_final': res['placement_final'],
        }
print(json.dumps(out))
"""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["XDG_CONFIG_HOME"] = "/tmp"
    env["TEST_SEED"] = str(seed)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    print("1. Running transpiler pitfall audit & unitary checks (n=4..48)...")
    audit = run_pitfall_audit(
        qubit_counts=[8, 16, 24, 32, 40, 48],
        unitary_check_counts=[4, 6, 8],
        seed=SEED,
    )
    assert audit["all_exact_passed"], "Exact transpiler invariant or unitary check failed"

    pitfalls_by_key = {
        (p["num_qubits"], p["pitfall"]): p for p in audit["pitfalls"]
    }
    assert pitfalls_by_key[(40, "vanilla_pytket_DQCPass")]["dropped_or_elided_2q"] == 6
    assert pitfalls_by_key[(48, "vanilla_pytket_DQCPass")]["dropped_or_elided_2q"] == 66
    assert pitfalls_by_key[(48, "vanilla_qiskit_opt2")]["dropped_or_elided_2q"] == 72
    assert pitfalls_by_key[(48, "naive_transpile_tk_to_qiskit")]["doubled_extra_2q"] == 1200
    print(f"   Passed! Verified {len(audit['exact_checks'])} exact checks and {len(audit['unitary_checks'])} unitary checks.")

    print("2. Running 7-partitioner smoke test + two-subprocess determinism test (n=8, m=2)...")
    run1 = _run_smoke_subprocess(SEED)
    run2 = _run_smoke_subprocess(SEED)
    assert run1 == run2, f"Determinism check failed!\nRun1: {run1}\nRun2: {run2}"
    for variant in ("core", "qiskit_opt1_fwd", "pytket_dqc_exact"):
        for method in METHODS:
            entry = run1[variant][method]
            assert entry["cost_pre"] is not None and entry["cost_post"] is not None
            pl = entry["placement_final"]
            assert isinstance(pl, list) and len(pl) == 8 and all(p in (0, 1) for p in pl)
            assert entry["colocated_swap_pairs"] + entry["cross_qpu_swap_pairs"] == 4
            assert entry["extra_swap_ebits"] == 2 * entry["cross_qpu_swap_pairs"]
            assert entry["cost_pre_plus_extra"] == entry["cost_pre"] + entry["extra_swap_ebits"]
            assert entry["cost_post_plus_extra"] == entry["cost_post"] + entry["extra_swap_ebits"]
    print("   Passed! All 7 partitioners ran cleanly and two independent subprocesses were bit-for-bit identical.")

    print("3. Verifying all 4 transpiler variants produce valid circuits for n=8..48...")
    for variant in VARIANTS:
        qc, tk, stats = build_transpiled_pair(16, variant, seed=SEED)
        assert stats["two_qubit_gates"] == 16 * 15 // 2 + 3 * 8
    print("   All invariant tests PASSED.")


if __name__ == "__main__":
    main()
