"""
Thin Qiskit-to-Q-DICE adapter for distributed QFT experiments on IBM Brisbane.

Delegates QPU slicing, nonlocal link noise channels, and boundary-aware layout
mapping to `qdice` (arXiv:2606.11340), providing only the vendor-specific glue
that Q-DICE leaves as extension points:
  1. Wrapping `FakeBrisbane` into a `qdice.QPUBackend` and slicing compact
     2-QPU partitions around the nonlocal bridge `(66, 73)`.
  2. Merging calibrated intra-QPU `FakeBrisbane` noise (symmetrized to match
     Q-DICE's undirected edges) with Q-DICE's nonlocal link Kraus channel.
  3. Auditing `qdice.distributed_aware_mapping()` trials for partition
     compliance and minimum nonlocal bridge gate count.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Sequence, Tuple, Union

from qiskit import QuantumCircuit
from qiskit_aer.noise import NoiseModel, QuantumError
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from qdice import (
    EntanglementLinkParams,
    HamiltonianLinkParams,
    MappingResult,
    QPUBackend,
    build_density_matrix_noise_model,
    distributed_aware_mapping,
    entanglement_link_kraus,
    get_reference_link_params,
    hamiltonian_link_kraus,
    hardware_delay_duration,
    slice_qpu,
)

BRISBANE_COMM_PORTS: Tuple[int, int] = (66, 73)
BRISBANE_NONLOCAL_EDGE: Tuple[int, int] = (66, 73)

# Compact connected subgraphs around ports 66 (dev0) and 73 (dev1) on Brisbane.
_BRISBANE_POOLS: Dict[int, Dict[str, set[int]]] = {
    14: {"dev0": {67, 68, 55, 49, 48, 65}, "dev1": {84, 85, 86, 87, 83, 88}},
    13: {"dev0": {67, 68, 55, 49, 48, 65}, "dev1": {84, 85, 86, 87, 83}},
    12: {"dev0": {67, 68, 55, 49, 48}, "dev1": {84, 85, 86, 87, 83}},
    11: {"dev0": {67, 68, 55, 49, 48}, "dev1": {84, 85, 86, 87}},
    10: {"dev0": {67, 68, 55, 49}, "dev1": {84, 85, 86, 87}},
    9: {"dev0": {67, 68, 55, 49}, "dev1": {84, 85, 86}},
    8: {"dev0": {67, 68, 55}, "dev1": {84, 85, 86}},
    7: {"dev0": {67, 68, 55}, "dev1": {84, 85}},
    6: {"dev0": {67, 68}, "dev1": {84, 85}},
    5: {"dev0": {67, 68}, "dev1": {84, 85}},
    4: {"dev0": {67}, "dev1": {85}},
}
_SMALL_POOL = {"dev0": {67}, "dev1": {85}}
_LARGE_POOL = {"dev0": set(range(12, 62)), "dev1": set(range(75, 126))}

LinkParams = Union[HamiltonianLinkParams, EntanglementLinkParams]


def expected_ebit_count(n_qubits: int, device_size: int, method: str) -> int:
    """Exact number of e-bit Bell pairs required by a 2-QPU distributed QFT."""
    if n_qubits <= 1:
        return 0
    n0 = min(n_qubits, device_size)
    n1 = n_qubits - n0
    if n1 <= 0:
        return 0
    if method == "gate_packed":
        return n0
    if method == "naive":
        return n0 * n1
    raise ValueError(f"Unknown dQFT method '{method}'.")


def wrap_qiskit_backend(backend=None) -> QPUBackend:
    """Convert a Qiskit backend (default: FakeBrisbane) into a `qdice.QPUBackend`."""
    backend = backend or FakeBrisbane()
    cfg = backend.configuration()
    return QPUBackend(
        num_qubits=backend.num_qubits,
        coupling_map=[tuple(e) for e in cfg.coupling_map],
        basis_gates=tuple(cfg.basis_gates),
    )


def slice_brisbane_backend(
    num_circuit_qubits: int,
    backend=None,
    monolithic: Optional[QPUBackend] = None,
) -> QPUBackend:
    """Slice Brisbane into (`dev0`, `dev1`, `unused`) via `qdice.slice_qpu()`."""
    mono = monolithic or wrap_qiskit_backend(backend)
    pools = (
        _BRISBANE_POOLS[num_circuit_qubits]
        if num_circuit_qubits in _BRISBANE_POOLS
        else (_SMALL_POOL if num_circuit_qubits <= 3 else _LARGE_POOL)
    )
    port0, port1 = BRISBANE_COMM_PORTS
    dev0 = sorted(pools["dev0"] | {port0})
    dev1 = sorted(pools["dev1"] | {port1})
    unused = sorted(set(range(mono.num_qubits)) - set(dev0) - set(dev1))
    return slice_qpu(
        mono,
        partitions={"dev0": dev0, "dev1": dev1, "unused": unused},
        nonlocal_edges=[BRISBANE_NONLOCAL_EDGE],
    )


def build_brisbane_base_noise_model(backend=None) -> NoiseModel:
    """
    Build `FakeBrisbane`'s Aer `NoiseModel` and mirror unidirectional local
    `ecr` errors onto reverse pairs `(v, u)` to match Q-DICE's undirected edges.
    """
    nm = NoiseModel.from_backend(backend or FakeBrisbane())
    for (u, v), err in list(nm._local_quantum_errors.get("ecr", {}).items()):
        if (v, u) not in nm._local_quantum_errors.get("ecr", {}):
            nm.add_quantum_error(err, "ecr", [v, u], warnings=False)
    return nm


def _resolve_link_error(
    link_reference: Optional[str],
    link_params: Optional[LinkParams],
    local_ecr_ns: float = 660.0,
) -> Tuple[Optional[LinkParams], Optional[QuantumError], dict]:
    if link_params is None and link_reference is None:
        return None, None, {"link_reference": None, "link_type": "Brisbane_OnChip_Only"}

    params = link_params or get_reference_link_params(link_reference)
    if isinstance(params, HamiltonianLinkParams):
        amp, phase = hamiltonian_link_kraus(params)
        sq = amp.compose(phase)
        t_us = params.t_link_ns / 1000.0
        meta = {
            "link_reference": link_reference or "custom_hamiltonian",
            "link_type": "Hamiltonian-Mediated",
            "t1_us": params.t1_us,
            "t2_us": params.t2_us,
            "t_link_ns": params.t_link_ns,
            "gamma_amp_damp": round(1.0 - math.exp(-t_us / params.t1_us), 6),
            "lambda_phase_damp": round(1.0 - math.exp(-t_us / params.t2_us), 6),
            "hardware_mode_delay_ns": round(
                hardware_delay_duration(params.t_link_ns, local_ecr_ns), 2
            ),
        }
        return params, QuantumError(sq.tensor(sq)), meta

    if isinstance(params, EntanglementLinkParams):
        meta = {
            "link_reference": link_reference or "custom_entanglement",
            "link_type": "Entanglement-Mediated",
            "link_error_probability": params.link_error_probability,
            "t_link_ns": params.t_link_ns,
        }
        return params, QuantumError(entanglement_link_kraus(params)), meta

    raise TypeError(f"Unsupported link_params type: {type(params)}")


def build_qdice_noise_model(
    link_reference: Optional[str] = "Chou_et_al",
    *,
    link_params: Optional[LinkParams] = None,
    backend=None,
    base_noise_model: Optional[NoiseModel] = None,
    nonlocal_edges: Sequence[Tuple[int, int]] = (BRISBANE_NONLOCAL_EDGE,),
    nonlocal_gate_name: str = "ecr",
    include_local_noise: bool = True,
) -> Tuple[NoiseModel, dict]:
    """
    Assemble an Aer `NoiseModel` combining intra-QPU `FakeBrisbane` noise with
    Q-DICE's nonlocal link noise on `nonlocal_edges` (or pure Q-DICE link noise
    via `build_density_matrix_noise_model()` when `include_local_noise=False`).
    """
    params, link_err, meta = _resolve_link_error(link_reference, link_params)
    meta.update(
        include_local_noise=include_local_noise,
        nonlocal_edges=[list(e) for e in nonlocal_edges],
        nonlocal_gate_name=nonlocal_gate_name,
    )

    if not include_local_noise:
        directed = [pair for a, b in nonlocal_edges for pair in ((a, b), (b, a))]
        if isinstance(params, HamiltonianLinkParams):
            nm = build_density_matrix_noise_model(
                hamiltonian_edges=[(e, params) for e in directed],
                nonlocal_gate_name=nonlocal_gate_name,
            )
        elif isinstance(params, EntanglementLinkParams):
            nm = build_density_matrix_noise_model(
                entanglement_edges=[(e, params) for e in directed],
                nonlocal_gate_name=nonlocal_gate_name,
            )
        else:
            nm = NoiseModel()
        return nm, meta

    nm = (
        copy.deepcopy(base_noise_model)
        if base_noise_model is not None
        else build_brisbane_base_noise_model(backend)
    )
    if link_err is not None:
        gate_table = nm._local_quantum_errors.get(nonlocal_gate_name, {})
        for a, b in nonlocal_edges:
            gate_table.pop((a, b), None)
            gate_table.pop((b, a), None)
            nm.add_quantum_error(link_err, nonlocal_gate_name, [a, b], warnings=False)
            nm.add_quantum_error(link_err, nonlocal_gate_name, [b, a], warnings=False)
    return nm, meta


def audit_mapped_circuit(
    circuit: QuantumCircuit,
    sliced_backend: QPUBackend,
    two_qubit_gate_name: str = "ecr",
) -> dict:
    """Count nonlocal, local, and illegal cross-boundary two-qubit gates."""
    nonlocal_sets = {frozenset(e) for e in sliced_backend.nonlocal_edges}
    active = [set(qs) for lbl, qs in sliced_backend.partitions.items() if lbl != "unused"]
    nonlocal_2q = local_2q = illegal_2q = 0
    for inst in circuit.data:
        if inst.operation.name != two_qubit_gate_name:
            continue
        q_set = frozenset(circuit.find_bit(q).index for q in inst.qubits)
        if q_set in nonlocal_sets:
            nonlocal_2q += 1
        elif any(q_set <= part for part in active):
            local_2q += 1
        else:
            illegal_2q += 1
    return {
        "nonlocal_2q_gates": nonlocal_2q,
        "local_2q_gates": local_2q,
        "illegal_cross_boundary_gates": illegal_2q,
    }


def map_dqft_circuit(
    circuit: QuantumCircuit,
    sliced_backend: QPUBackend,
    *,
    expected_ebits: Optional[int] = None,
    num_trials: int = 20,
    seed: int = 123456789,
    comm_ports: Tuple[int, int] = BRISBANE_COMM_PORTS,
) -> Tuple[MappingResult, dict]:
    """
    Map a dQFT circuit via `qdice.distributed_aware_mapping()` across
    `num_trials` iterations, preferring zero-bridge-SWAP compliant layouts.
    """
    v_parts: Dict[int, str] = {}
    comm_anc: Dict[int, int] = {}
    for idx, q in enumerate(circuit.qubits):
        _, reg_info = circuit.find_bit(q)
        rname, ridx = reg_info[0][0].name, reg_info[0][1]
        if rname == "q_comm":
            v_parts[idx] = f"dev{ridx}"
            comm_anc[idx] = comm_ports[ridx]
        else:
            v_parts[idx] = rname

    best_exact: Optional[Tuple[MappingResult, dict]] = None
    best_fallback: Optional[Tuple[MappingResult, dict]] = None
    bridge_swap_trials = 0

    for i in range(num_trials):
        try:
            cand = distributed_aware_mapping(
                circuit, sliced_backend, v_parts, comm_anc, num_iterations=1, seed=seed + i
            )
        except RuntimeError:
            continue

        audit = audit_mapped_circuit(cand.circuit, sliced_backend)
        if audit["illegal_cross_boundary_gates"] != 0:
            continue

        if expected_ebits is None or audit["nonlocal_2q_gates"] == expected_ebits:
            if best_exact is None or cand.depth < best_exact[0].depth:
                best_exact = (cand, audit)
        else:
            bridge_swap_trials += 1
            if best_fallback is None or (audit["nonlocal_2q_gates"], cand.depth) < (
                best_fallback[1]["nonlocal_2q_gates"],
                best_fallback[0].depth,
            ):
                best_fallback = (cand, audit)

    chosen = best_exact or best_fallback
    if chosen is None:
        raise RuntimeError(f"Q-DICE mapping found no valid layout in {num_trials} trials.")

    res, audit = chosen
    res = MappingResult(res.circuit, res.layout, res.depth, num_trials)
    audit.update(
        rejected_bridge_swap_trials=bridge_swap_trials,
        trials_run=num_trials,
        exact_bridge_ebits=best_exact is not None,
    )
    return res, audit
