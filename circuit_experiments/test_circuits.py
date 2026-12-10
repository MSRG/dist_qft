"""
Smoke tests for circuit construction and noiseless compute-uncompute fidelity.

Run from the repository root with:
    uv run pytest circuit_experiments/
"""

import pytest
from qiskit_aer import AerSimulator

from circuit_experiments.benchmarks import (
    clean_counts,
    generate_compute_uncompute_circuits,
    generate_default_benchmark_suite,
)
from circuit_experiments.circuit import (
    cat_disentangler,
    cat_entangler,
    default_device_size,
    qft_circuit_dist,
    qft_circuit_dist_naive,
)


def test_cat_entangler_shape():
    qc = cat_entangler()
    assert qc.num_qubits == 3
    assert qc.num_clbits == 1


def test_cat_disentangler_shape():
    qc = cat_disentangler()
    assert qc.num_qubits == 2
    assert qc.num_clbits == 1


def test_qft_circuit_dist_register_names():
    qc = qft_circuit_dist(n_qubits=4, n_devices=2, device_size=2)
    reg_names = [reg.name for reg in qc.qregs]
    assert reg_names == ["dev0", "dev1", "q_comm"]
    assert qc.num_qubits == 4 + 2  # data qubits + one comm qubit per device


def test_qft_circuit_dist_rejects_oversized_input():
    result = qft_circuit_dist(n_qubits=10, n_devices=2, device_size=2)
    assert result is None


def test_qft_circuit_dist_uneven_split():
    # 5 qubits across 2 devices of size 3 -> dev0 gets 3, dev1 gets remainder (2).
    qc = qft_circuit_dist(n_qubits=5, n_devices=2, device_size=3)
    sizes = {reg.name: len(reg) for reg in qc.qregs}
    assert sizes["dev0"] == 3
    assert sizes["dev1"] == 2
    assert sizes["q_comm"] == 2


def test_generate_compute_uncompute_circuits_count():
    circuits = generate_compute_uncompute_circuits(n_qubits=3, n_devices=2, device_size=2)
    assert len(circuits) == 2 ** 3
    for qc in circuits:
        assert qc.cregs[-1].name == "meas"
        assert len(qc.cregs[-1]) == 3


def test_generate_compute_uncompute_rejects_single_qubit():
    with pytest.raises(ValueError, match="n_qubits >= 2"):
        generate_compute_uncompute_circuits(n_qubits=1, n_devices=2, device_size=1)


def test_generate_default_benchmark_suite_sizes():
    suite = generate_default_benchmark_suite(qubit_sizes=range(2, 5))
    assert set(suite.keys()) == {2, 3, 4}
    assert len(suite[2]) == 4
    assert len(suite[3]) == 8
    assert len(suite[4]) == 16


def test_naive_vs_gate_packed_ebit_counts():
    # For 4 qubits split 2+2 across 2 devices:
    # gate-packed uses 2 e-bits (4 mid-circuit measurements);
    # naive uses 2*2 = 4 e-bits (8 mid-circuit measurements).
    qc_gp = qft_circuit_dist(n_qubits=4, n_devices=2, device_size=2)
    qc_naive = qft_circuit_dist_naive(n_qubits=4, n_devices=2, device_size=2)

    assert qc_gp.count_ops()["measure"] == 4
    assert qc_naive.count_ops()["measure"] == 8
    assert qc_gp.count_ops()["cp"] == qc_naive.count_ops()["cp"] == 6


def test_noiseless_compute_uncompute_both_methods():
    sim = AerSimulator()
    for method in ("gate_packed", "naive"):
        for n in (2, 3, 4):
            circs = generate_compute_uncompute_circuits(
                n_qubits=n, n_devices=2, device_size=default_device_size(n), method=method
            )
            result = sim.run(circs, shots=50, seed_simulator=7).result()
            ideal = "0" * n
            for idx in range(len(circs)):
                cleaned = clean_counts(result.get_counts(idx))
                assert cleaned == {ideal: 50}, f"{method} n={n} x={idx}: {cleaned}"
