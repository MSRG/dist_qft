"""
Verification tests for the distributed QFT circuit experiments and Q-DICE adapter.

Tests:
  1. Distributed IonQ Forte Enterprise 1 stitching via `qdice.stitch_qpus()`.
  2. Calibrated IonQ Forte Enterprise 1 local + entanglement-mediated link noise.
  3. Strict boundary compliance & exact e-bit counts on IonQ Forte Enterprise 1.
  4. Exact 100% noiseless compute-uncompute fidelity on IonQ-mapped circuits.
  5. QPU slicing, boundary compliance, noiseless exactness, and noise models on
     IBM FakeBrisbane (optional backend).
"""

from __future__ import annotations

import sys
from pathlib import Path

from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from qdice import EntanglementLinkParams  # noqa: E402

from dqft import (  # noqa: E402
    generate_compute_uncompute_circuits,
    qft_circuit_dist,
    qft_circuit_dist_naive,
)
from dqft.analysis import clean_counts  # noqa: E402
from dqft.qdice_adapter import (  # noqa: E402
    BRISBANE_NONLOCAL_EDGE,
    IONQ_FORTE_COMM_PORTS,
    IONQ_FORTE_ENTERPRISE_SPECS,
    IONQ_FORTE_NONLOCAL_EDGE,
    build_brisbane_base_noise_model,
    build_ionq_base_noise_model,
    build_ionq_qdice_noise_model,
    build_qdice_noise_model,
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    stitch_ionq_backend,
    wrap_qiskit_backend,
)
from run_circuit_experiments import build_transpiled_compute_uncompute_batch  # noqa: E402


def test_ionq_forte_enterprise_stitching():
    stitched = stitch_ionq_backend(n_devices=2)

    assert stitched.num_qubits == 72
    assert stitched.nonlocal_edges == [IONQ_FORTE_NONLOCAL_EDGE]
    assert stitched.communication_ancillas == list(IONQ_FORTE_COMM_PORTS)
    assert stitched.partitions["dev0"] == list(range(36))
    assert stitched.partitions["dev1"] == list(range(36, 72))

    # Each QPU must be all-to-all internally (36*35/2 = 630 edges each) + 1 nonlocal link.
    assert len(stitched.restricted_coupling_map()) == 2 * (36 * 35 // 2) + 1

    q_to_part = {q: p for p, qs in stitched.partitions.items() for q in qs}
    for u, v in stitched.restricted_coupling_map():
        if q_to_part[u] != q_to_part[v]:
            assert (min(u, v), max(u, v)) == IONQ_FORTE_NONLOCAL_EDGE


def test_ionq_mapping_strict_boundary_compliance():
    stitched = stitch_ionq_backend(n_devices=2)

    for method, builder in [
        ("gate_packed", qft_circuit_dist),
        ("naive", qft_circuit_dist_naive),
    ]:
        for n in (2, 3, 4, 8):
            dev_size = (n + 1) // 2
            qc = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            res, audit = map_dqft_circuit(
                qc, stitched, expected_ebits=exp_ebits, num_trials=3, seed=123456789
            )
            assert audit["illegal_cross_boundary_gates"] == 0
            assert audit["nonlocal_2q_gates"] == exp_ebits
            assert audit["exact_bridge_ebits"] is True
            assert res.layout[n] == IONQ_FORTE_COMM_PORTS[0]
            assert res.layout[n + 1] == IONQ_FORTE_COMM_PORTS[1]


def test_ionq_noiseless_compute_uncompute_exact():
    stitched = stitch_ionq_backend(n_devices=2)
    sim = AerSimulator(method="statevector")

    for method, builder in [
        ("gate_packed", qft_circuit_dist),
        ("naive", qft_circuit_dist_naive),
    ]:
        bench1 = generate_compute_uncompute_circuits(1, 2, 1, method=method)
        mapped1 = [
            map_dqft_circuit(qc, stitched, expected_ebits=0, num_trials=1, seed=7 + i)[0].circuit
            for i, qc in enumerate(bench1)
        ]
        res1 = sim.run(mapped1, shots=40, seed_simulator=7).result()
        for idx in range(len(mapped1)):
            assert clean_counts(res1.get_counts(idx)) == {"0": 40}

        for n in (2, 3, 4):
            dev_size = (n + 1) // 2
            dist_qft = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            mapped_core, _ = map_dqft_circuit(
                dist_qft, stitched, expected_ebits=exp_ebits, num_trials=3, seed=7
            )
            batch = build_transpiled_compute_uncompute_batch(
                n, mapped_core.circuit, basis_gates=IONQ_FORTE_ENTERPRISE_SPECS.basis_gates
            )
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

    try:
        build_ionq_qdice_noise_model("Chou_et_al", specs=specs, base_noise_model=base_nm)
        raise AssertionError("Expected ValueError for Hamiltonian link on IonQ system.")
    except ValueError:
        pass

    stitched = stitch_ionq_backend(n_devices=2, specs=specs)
    dist_qft = qft_circuit_dist(4, n_devices=2, device_size=2)
    mapped_core, _ = map_dqft_circuit(dist_qft, stitched, expected_ebits=2, num_trials=2, seed=7)
    batch = build_transpiled_compute_uncompute_batch(
        4, mapped_core.circuit, basis_gates=specs.basis_gates
    )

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


def test_qdice_brisbane_slicing():
    mono = wrap_qiskit_backend(FakeBrisbane())
    sliced = slice_brisbane_backend(num_circuit_qubits=6, monolithic=mono)

    assert sliced.num_qubits == 127
    assert sliced.nonlocal_edges == [BRISBANE_NONLOCAL_EDGE]
    assert sliced.communication_ancillas == [66, 73]
    assert 66 in sliced.partitions["dev0"]
    assert 73 in sliced.partitions["dev1"]
    assert len(set(sliced.partitions["dev0"]) | set(sliced.partitions["dev1"]) | set(sliced.partitions["unused"])) == 127

    q_to_part = {q: p for p, qs in sliced.partitions.items() for q in qs}
    for u, v in sliced.restricted_coupling_map():
        if q_to_part[u] != q_to_part[v]:
            assert (min(u, v), max(u, v)) == BRISBANE_NONLOCAL_EDGE


def test_qdice_mapping_strict_boundary_compliance():
    mono = wrap_qiskit_backend(FakeBrisbane())

    for method, builder in [("gate_packed", qft_circuit_dist), ("naive", qft_circuit_dist_naive)]:
        for n in (2, 3, 4):
            dev_size = (n + 1) // 2
            qc = builder(n, n_devices=2, device_size=dev_size)
            sliced = slice_brisbane_backend(qc.num_qubits, monolithic=mono)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            res, audit = map_dqft_circuit(qc, sliced, expected_ebits=exp_ebits, num_trials=10, seed=123456789)
            assert audit["illegal_cross_boundary_gates"] == 0
            assert audit["nonlocal_2q_gates"] == exp_ebits
            assert res.layout[n] == 66 and res.layout[n + 1] == 73

    qc8 = qft_circuit_dist(8, n_devices=2, device_size=4)
    _, audit8 = map_dqft_circuit(qc8, slice_brisbane_backend(qc8.num_qubits, monolithic=mono), expected_ebits=4, num_trials=10)
    assert audit8["illegal_cross_boundary_gates"] == 0
    assert audit8["nonlocal_2q_gates"] == 4


def test_qdice_noiseless_compute_uncompute_exact():
    mono = wrap_qiskit_backend(FakeBrisbane())
    sim = AerSimulator(method="statevector")

    for method, builder in [("gate_packed", qft_circuit_dist), ("naive", qft_circuit_dist_naive)]:
        bench1 = generate_compute_uncompute_circuits(1, 2, 1, method=method)
        sliced1 = slice_brisbane_backend(bench1[0].num_qubits, monolithic=mono)
        mapped1 = [map_dqft_circuit(qc, sliced1, expected_ebits=0, num_trials=1, seed=7 + i)[0].circuit for i, qc in enumerate(bench1)]
        res1 = sim.run(mapped1, shots=40, seed_simulator=7).result()
        for idx in range(len(mapped1)):
            assert clean_counts(res1.get_counts(idx)) == {"0": 40}

        for n in (2, 3, 4):
            dev_size = (n + 1) // 2
            dist_qft = builder(n, n_devices=2, device_size=dev_size)
            sliced = slice_brisbane_backend(dist_qft.num_qubits, monolithic=mono)
            mapped_core, _ = map_dqft_circuit(
                dist_qft, sliced, expected_ebits=expected_ebit_count(n, dev_size, method), num_trials=5, seed=7
            )
            batch = build_transpiled_compute_uncompute_batch(n, mapped_core.circuit)
            res = sim.run(batch, shots=40, seed_simulator=7).result()
            ideal = "0" * n
            for idx in range(len(batch)):
                assert clean_counts(res.get_counts(idx)) == {ideal: 40}


def test_qdice_noise_models_inject_nonlocal_error():
    backend = FakeBrisbane()
    mono = wrap_qiskit_backend(backend)
    base_nm = build_brisbane_base_noise_model(backend)

    nm_chou, meta_chou = build_qdice_noise_model("Chou_et_al", backend=backend, base_noise_model=base_nm)
    assert meta_chou["link_type"] == "Hamiltonian-Mediated"
    assert (66, 73) in nm_chou._local_quantum_errors["ecr"]
    assert (73, 66) in nm_chou._local_quantum_errors["ecr"]

    nm_main, meta_main = build_qdice_noise_model("Main_et_al", backend=backend, base_noise_model=base_nm)
    assert meta_main["link_type"] == "Entanglement-Mediated"
    assert meta_main["link_error_probability"] == 0.14

    dist_qft = qft_circuit_dist(4, n_devices=2, device_size=2)
    mapped_core, _ = map_dqft_circuit(dist_qft, slice_brisbane_backend(dist_qft.num_qubits, monolithic=mono), expected_ebits=2, num_trials=5, seed=7)
    batch = build_transpiled_compute_uncompute_batch(4, mapped_core.circuit)

    nm_zero, _ = build_qdice_noise_model(None, link_params=EntanglementLinkParams(0.0, 0.0), backend=backend, include_local_noise=False)
    nm_high, _ = build_qdice_noise_model(None, link_params=EntanglementLinkParams(0.99, 0.0), backend=backend, include_local_noise=False)

    c_zero = clean_counts(AerSimulator(method="statevector", noise_model=nm_zero).run(batch[15], shots=200, seed_simulator=42).result().get_counts())
    c_high = clean_counts(AerSimulator(method="statevector", noise_model=nm_high).run(batch[15], shots=200, seed_simulator=42).result().get_counts())
    assert c_zero.get("0000", 0) == 200
    assert c_high.get("0000", 0) < 60
