"""
Verification tests for the distributed QFT circuit experiments and Q-DICE
adapter on 2x IonQ Forte Enterprise 1 (`qdice.stitch_qpus`).

Run from the repository root with:
    uv run pytest circuit_experiments/
"""

from __future__ import annotations

import pytest
from qdice import EntanglementLinkParams
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer import AerSimulator

from circuit_experiments.benchmarks import (
    build_transpiled_compute_uncompute_batch,
    clean_counts,
)
from circuit_experiments.circuit import (
    DIST_QFT_BUILDERS,
    default_device_size,
    qft_circuit_dist,
)
from circuit_experiments.qdice_adapter import (
    IONQ_FORTE_COMM_PORTS,
    IONQ_FORTE_ENTERPRISE_SPECS,
    IONQ_FORTE_NONLOCAL_EDGE,
    build_ionq_base_noise_model,
    build_ionq_qdice_noise_model,
    expected_ebit_count,
    map_dqft_circuit,
    stitch_ionq_backend,
)


def test_ionq_forte_enterprise_stitching():
    stitched = stitch_ionq_backend(n_devices=2)

    assert stitched.num_qubits == 72
    assert stitched.nonlocal_edges == [IONQ_FORTE_NONLOCAL_EDGE]
    assert stitched.communication_ancillas == list(IONQ_FORTE_COMM_PORTS)
    assert stitched.partitions["dev0"] == list(range(36))
    assert stitched.partitions["dev1"] == list(range(36, 72))
    assert len(stitched.restricted_coupling_map()) == 2 * (36 * 35 // 2) + 1

    q_to_part = {q: p for p, qs in stitched.partitions.items() for q in qs}
    for u, v in stitched.restricted_coupling_map():
        if q_to_part[u] != q_to_part[v]:
            assert (min(u, v), max(u, v)) == IONQ_FORTE_NONLOCAL_EDGE


def test_ionq_mapping_strict_boundary_compliance():
    stitched = stitch_ionq_backend(n_devices=2)
    port0, port1 = IONQ_FORTE_COMM_PORTS

    for method, builder in DIST_QFT_BUILDERS.items():
        for n in (2, 3, 4, 8):
            dev_size = default_device_size(n)
            qc = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            res, audit = map_dqft_circuit(
                qc, stitched, expected_ebits=exp_ebits, num_trials=3, seed=123456789
            )
            assert audit["illegal_cross_boundary_gates"] == 0
            assert audit["nonlocal_2q_gates"] == exp_ebits
            assert audit["exact_bridge_ebits"] is True
            assert res.layout[n] == port0
            assert res.layout[n + 1] == port1


def test_ionq_noiseless_compute_uncompute_exact():
    stitched = stitch_ionq_backend(n_devices=2)
    sim = AerSimulator(method="statevector")

    for method, builder in DIST_QFT_BUILDERS.items():
        for n in (2, 3, 4):
            dev_size = default_device_size(n)
            dist_qft = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            mapped_core, _ = map_dqft_circuit(
                dist_qft, stitched, expected_ebits=exp_ebits, num_trials=3, seed=7
            )
            batch = build_transpiled_compute_uncompute_batch(n, mapped_core.circuit)
            res = sim.run(batch, shots=40, seed_simulator=7).result()
            ideal = "0" * n
            for idx in range(len(batch)):
                cleaned = clean_counts(res.get_counts(idx))
                assert cleaned == {ideal: 40}, f"IonQ {method} n={n} x={idx}: {cleaned}"


def test_ionq_entanglement_noise_model():
    specs = IONQ_FORTE_ENTERPRISE_SPECS
    base_nm = build_ionq_base_noise_model(specs)

    f1 = float(average_gate_fidelity(base_nm._default_quantum_errors["rx"].to_quantumchannel()))
    f2 = float(average_gate_fidelity(base_nm._default_quantum_errors["rzz"].to_quantumchannel()))
    assert abs(f1 - specs.fidelity_1q) < 1e-6
    assert abs(f2 - specs.fidelity_2q) < 1e-6

    nm_main, meta_main = build_ionq_qdice_noise_model(
        "Main_et_al", specs=specs, base_noise_model=base_nm
    )
    assert meta_main["link_type"] == "Entanglement-Mediated"
    assert meta_main["link_error_probability"] == 0.14
    assert meta_main["hardware_specs"]["backend_name"] == "ionq.qpu.forte-enterprise-1"
    assert (0, 36) in nm_main._local_quantum_errors["rzz"]
    assert (36, 0) in nm_main._local_quantum_errors["rzz"]

    with pytest.raises(ValueError, match="Entanglement-Mediated"):
        build_ionq_qdice_noise_model("Chou_et_al", specs=specs, base_noise_model=base_nm)

    stitched = stitch_ionq_backend(n_devices=2, specs=specs)
    dist_qft = qft_circuit_dist(4, n_devices=2, device_size=2)
    mapped_core, _ = map_dqft_circuit(dist_qft, stitched, expected_ebits=2, num_trials=2, seed=7)
    batch = build_transpiled_compute_uncompute_batch(4, mapped_core.circuit)

    nm_zero, _ = build_ionq_qdice_noise_model(
        link_reference=None,
        link_params=EntanglementLinkParams(link_error_probability=0.0, t_link_ns=0.0),
        specs=specs,
        include_local_noise=False,
    )
    nm_high, _ = build_ionq_qdice_noise_model(
        link_reference=None,
        link_params=EntanglementLinkParams(link_error_probability=0.99, t_link_ns=0.0),
        specs=specs,
        include_local_noise=False,
    )

    c_zero = clean_counts(
        AerSimulator(method="statevector", noise_model=nm_zero)
        .run(batch[15], shots=200, seed_simulator=42)
        .result()
        .get_counts()
    )
    c_high = clean_counts(
        AerSimulator(method="statevector", noise_model=nm_high)
        .run(batch[15], shots=200, seed_simulator=42)
        .result()
        .get_counts()
    )
    assert c_zero.get("0000", 0) == 200
    assert c_high.get("0000", 0) < 60
