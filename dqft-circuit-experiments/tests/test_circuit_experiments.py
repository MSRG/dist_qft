"""
Verification tests for the distributed QFT circuit experiments and Q-DICE adapter.

Parameterized across both supported distributed backends:
  - 2x IonQ Forte Enterprise 1 (`qdice.stitch_qpus`)
  - Sliced IBM FakeBrisbane (`qdice.slice_qpu`)
"""

from __future__ import annotations

import pytest
from qdice import EntanglementLinkParams
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from dqft import (
    DIST_QFT_BUILDERS,
    build_transpiled_compute_uncompute_batch,
    default_device_size,
    qft_circuit_dist,
)
from dqft.analysis import clean_counts
from dqft.qdice_adapter import (
    BRISBANE_COMM_PORTS,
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


def _backend_context(backend_kind: str):
    if backend_kind == "ionq_forte_enterprise":
        stitched = stitch_ionq_backend(n_devices=2)
        return {
            "qpu_factory": lambda _n_q: stitched,
            "comm_ports": IONQ_FORTE_COMM_PORTS,
            "nonlocal_edge": IONQ_FORTE_NONLOCAL_EDGE,
            "basis_gates": IONQ_FORTE_ENTERPRISE_SPECS.basis_gates,
            "num_trials": 3,
            "noise_builder": lambda link_ref, link_params, include_local: build_ionq_qdice_noise_model(
                link_reference=link_ref,
                link_params=link_params,
                include_local_noise=include_local,
            ),
        }
    fb = FakeBrisbane()
    mono = wrap_qiskit_backend(fb)
    return {
        "qpu_factory": lambda n_q: slice_brisbane_backend(n_q, monolithic=mono),
        "comm_ports": BRISBANE_COMM_PORTS,
        "nonlocal_edge": BRISBANE_NONLOCAL_EDGE,
        "basis_gates": None,
        "num_trials": 10,
        "noise_builder": lambda link_ref, link_params, include_local: build_qdice_noise_model(
            link_reference=link_ref,
            link_params=link_params,
            backend=fb,
            include_local_noise=include_local,
        ),
    }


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


def test_qdice_brisbane_slicing():
    mono = wrap_qiskit_backend(FakeBrisbane())
    sliced = slice_brisbane_backend(num_circuit_qubits=6, monolithic=mono)

    assert sliced.num_qubits == 127
    assert sliced.nonlocal_edges == [BRISBANE_NONLOCAL_EDGE]
    assert sliced.communication_ancillas == list(BRISBANE_COMM_PORTS)
    assert 66 in sliced.partitions["dev0"]
    assert 73 in sliced.partitions["dev1"]
    assert (
        len(set(sliced.partitions["dev0"]) | set(sliced.partitions["dev1"]) | set(sliced.partitions["unused"]))
        == 127
    )

    q_to_part = {q: p for p, qs in sliced.partitions.items() for q in qs}
    for u, v in sliced.restricted_coupling_map():
        if q_to_part[u] != q_to_part[v]:
            assert (min(u, v), max(u, v)) == BRISBANE_NONLOCAL_EDGE


@pytest.mark.parametrize("backend_kind", ["ionq_forte_enterprise", "fake_brisbane"])
def test_mapping_strict_boundary_compliance(backend_kind):
    ctx = _backend_context(backend_kind)
    port0, port1 = ctx["comm_ports"]

    for method, builder in DIST_QFT_BUILDERS.items():
        for n in (2, 3, 4):
            dev_size = default_device_size(n)
            qc = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            res, audit = map_dqft_circuit(
                qc,
                ctx["qpu_factory"](qc.num_qubits),
                expected_ebits=exp_ebits,
                num_trials=ctx["num_trials"],
                seed=123456789,
            )
            assert audit["illegal_cross_boundary_gates"] == 0
            assert audit["nonlocal_2q_gates"] == exp_ebits
            assert audit["exact_bridge_ebits"] is True
            assert res.layout[n] == port0
            assert res.layout[n + 1] == port1

    qc8 = qft_circuit_dist(8, n_devices=2, device_size=4)
    _, audit8 = map_dqft_circuit(
        qc8, ctx["qpu_factory"](qc8.num_qubits), expected_ebits=4, num_trials=ctx["num_trials"]
    )
    assert audit8["illegal_cross_boundary_gates"] == 0
    assert audit8["nonlocal_2q_gates"] == 4


@pytest.mark.parametrize("backend_kind", ["ionq_forte_enterprise", "fake_brisbane"])
def test_noiseless_compute_uncompute_exact(backend_kind):
    ctx = _backend_context(backend_kind)
    sim = AerSimulator(method="statevector")

    for method, builder in DIST_QFT_BUILDERS.items():
        for n in (2, 3, 4):
            dev_size = default_device_size(n)
            dist_qft = builder(n, n_devices=2, device_size=dev_size)
            exp_ebits = expected_ebit_count(n, dev_size, method)
            mapped_core, _ = map_dqft_circuit(
                dist_qft,
                ctx["qpu_factory"](dist_qft.num_qubits),
                expected_ebits=exp_ebits,
                num_trials=min(ctx["num_trials"], 5),
                seed=7,
            )
            batch = build_transpiled_compute_uncompute_batch(
                n, mapped_core.circuit, basis_gates=ctx["basis_gates"]
            )
            res = sim.run(batch, shots=40, seed_simulator=7).result()
            ideal = "0" * n
            for idx in range(len(batch)):
                cleaned = clean_counts(res.get_counts(idx))
                assert cleaned == {ideal: 40}, f"{backend_kind} {method} n={n} x={idx}: {cleaned}"


@pytest.mark.parametrize("backend_kind", ["ionq_forte_enterprise", "fake_brisbane"])
def test_nonlocal_noise_injection(backend_kind):
    ctx = _backend_context(backend_kind)
    dist_qft = qft_circuit_dist(4, n_devices=2, device_size=2)
    mapped_core, _ = map_dqft_circuit(
        dist_qft, ctx["qpu_factory"](dist_qft.num_qubits), expected_ebits=2, num_trials=5, seed=7
    )
    batch = build_transpiled_compute_uncompute_batch(
        4, mapped_core.circuit, basis_gates=ctx["basis_gates"]
    )

    nm_zero, _ = ctx["noise_builder"](None, EntanglementLinkParams(0.0, 0.0), False)
    nm_high, _ = ctx["noise_builder"](None, EntanglementLinkParams(0.99, 0.0), False)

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


def test_ionq_calibrated_noise_model_and_regime_guard():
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


def test_brisbane_hamiltonian_and_entanglement_noise_models():
    backend = FakeBrisbane()
    base_nm = build_brisbane_base_noise_model(backend)

    nm_chou, meta_chou = build_qdice_noise_model("Chou_et_al", backend=backend, base_noise_model=base_nm)
    assert meta_chou["link_type"] == "Hamiltonian-Mediated"
    assert (66, 73) in nm_chou._local_quantum_errors["ecr"]
    assert (73, 66) in nm_chou._local_quantum_errors["ecr"]

    _, meta_main = build_qdice_noise_model("Main_et_al", backend=backend, base_noise_model=base_nm)
    assert meta_main["link_type"] == "Entanglement-Mediated"
    assert meta_main["link_error_probability"] == 0.14
