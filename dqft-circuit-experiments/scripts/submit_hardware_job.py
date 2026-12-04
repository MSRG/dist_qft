"""
End-to-end hardware pipeline: build the compute-uncompute benchmark suite, map
each qubit-size group onto a Q-DICE-sliced IBM Brisbane partition, and submit
the transpiled batch to real IBM Quantum hardware.

Requires IBM_QUANTUM_TOKEN / IBM_QUANTUM_INSTANCE to be set (see .env.example).

Run with:
    python scripts/submit_hardware_job.py --backend ibm_brisbane --shots 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dqft import generate_default_benchmark_suite, qft_circuit_dist  # noqa: E402
from dqft.hardware import get_runtime_service, get_sampler, submit_circuits  # noqa: E402
from dqft.qdice_adapter import (  # noqa: E402
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    wrap_qiskit_backend,
)
from run_circuit_experiments import build_transpiled_compute_uncompute_batch  # noqa: E402


def build_all_circuits(backend, size_order=(1, 7, 6, 5, 4, 3, 2), num_trials=20, seed=123456789):
    """Map every compute-uncompute circuit onto Q-DICE-sliced Brisbane partitions."""
    monolithic = wrap_qiskit_backend(backend)
    suite = generate_default_benchmark_suite(qubit_sizes=size_order)

    all_circuits = []
    for n in size_order:
        device_size = (n + 1) // 2
        if n == 1:
            bench = suite[n]
            sliced = slice_brisbane_backend(bench[0].num_qubits, monolithic=monolithic)
            for idx, qc in enumerate(bench):
                mapped, _ = map_dqft_circuit(qc, sliced, expected_ebits=0, num_trials=1, seed=seed + idx)
                all_circuits.append(mapped.circuit)
        else:
            dist_qft = qft_circuit_dist(n, n_devices=2, device_size=device_size)
            sliced = slice_brisbane_backend(dist_qft.num_qubits, monolithic=monolithic)
            mapped, _ = map_dqft_circuit(
                dist_qft,
                sliced,
                expected_ebits=expected_ebit_count(n, device_size, "gate_packed"),
                num_trials=num_trials,
                seed=seed,
            )
            all_circuits.extend(build_transpiled_compute_uncompute_batch(n, mapped.circuit))
    return all_circuits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="ibm_brisbane", help="Real backend name to target.")
    parser.add_argument("--shots", type=int, default=200)
    args = parser.parse_args()

    service = get_runtime_service()
    sampler = get_sampler(service, args.backend)
    real_backend = service.backend(args.backend)

    all_circuits = build_all_circuits(real_backend)
    print(f"Built {len(all_circuits)} Q-DICE-mapped circuits.")

    job = submit_circuits(sampler, all_circuits, shots=args.shots)
    print(f"Job ID: {job.job_id()}  (save this for scripts/analyze_hardware_results.py)")


if __name__ == "__main__":
    main()
