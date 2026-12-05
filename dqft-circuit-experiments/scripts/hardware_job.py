"""
Submit and analyze real IBM Quantum Runtime hardware jobs for the distributed
QFT compute-uncompute benchmark suite.

Requires a user-supplied `.env` file (or exported env vars) containing
`IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_INSTANCE`.

Run with:
    uv run --env-file .env python scripts/hardware_job.py submit --backend ibm_brisbane --shots 200
    uv run --env-file .env python scripts/hardware_job.py analyze --job-id <job-id>
"""

from __future__ import annotations

import argparse

from dqft import (
    build_transpiled_compute_uncompute_batch,
    default_device_size,
    qft_circuit_dist,
)
from dqft.analysis import (
    clean_counts_list,
    compute_fidelity_by_size,
    group_counts_by_qubit_size,
)
from dqft.hardware import (
    fetch_job_result,
    get_runtime_service,
    get_sampler,
    submit_circuits,
)
from dqft.plotting import plot_fidelity_vs_size
from dqft.qdice_adapter import (
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    wrap_qiskit_backend,
)

DEFAULT_SIZE_ORDER = (7, 6, 5, 4, 3, 2)


def build_all_circuits(
    backend,
    size_order: tuple[int, ...] = DEFAULT_SIZE_ORDER,
    num_trials: int = 20,
    seed: int = 123456789,
):
    """Map every compute-uncompute circuit (n >= 2) onto Q-DICE-sliced Brisbane partitions."""
    monolithic = wrap_qiskit_backend(backend)
    all_circuits = []
    for n in size_order:
        if n < 2:
            raise ValueError(f"Hardware benchmark requires n >= 2, got {n}.")
        device_size = default_device_size(n)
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


def _cmd_submit(args) -> None:
    service = get_runtime_service()
    sampler = get_sampler(service, args.backend)
    real_backend = service.backend(args.backend)

    all_circuits = build_all_circuits(real_backend, size_order=tuple(args.size_order))
    print(f"Built {len(all_circuits)} Q-DICE-mapped circuits.")

    job = submit_circuits(sampler, all_circuits, shots=args.shots)
    print(f"Job ID: {job.job_id()}  (save this for `scripts/hardware_job.py analyze`)")


def _cmd_analyze(args) -> None:
    service = get_runtime_service()
    result = fetch_job_result(service, args.job_id)

    raw_counts = [res.data.meas.get_counts() for res in result]
    cleaned = clean_counts_list(raw_counts)
    grouped = group_counts_by_qubit_size(cleaned, args.size_order)
    fidelities = compute_fidelity_by_size(grouped)

    print("Fidelity by qubit size:")
    for size in sorted(fidelities):
        print(f"  {size}-qubit circuits: fidelity = {fidelities[size]:.2f}%")

    plot_fidelity_vs_size(fidelities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_submit = subparsers.add_parser("submit", help="Map benchmark circuits and submit to IBM Quantum.")
    p_submit.add_argument("--backend", default="ibm_brisbane", help="Real backend name to target.")
    p_submit.add_argument("--shots", type=int, default=200)
    p_submit.add_argument("--size-order", nargs="+", type=int, default=list(DEFAULT_SIZE_ORDER))

    p_analyze = subparsers.add_parser("analyze", help="Fetch job results and plot fidelity vs. size.")
    p_analyze.add_argument("--job-id", required=True, help="IBM Quantum Runtime job ID to fetch.")
    p_analyze.add_argument("--size-order", nargs="+", type=int, default=list(DEFAULT_SIZE_ORDER))

    args = parser.parse_args()
    if args.command == "submit":
        _cmd_submit(args)
    else:
        _cmd_analyze(args)


if __name__ == "__main__":
    main()
