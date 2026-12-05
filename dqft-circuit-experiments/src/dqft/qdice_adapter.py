"""
Thin Qiskit-to-Q-DICE adapter for distributed QFT circuit experiments.

Delegates QPU stitching/slicing, nonlocal link noise channels, and
boundary-aware layout mapping to `qdice` (arXiv:2606.11340), providing only
the backend-specific glue that Q-DICE leaves as extension points:
  1. Distributed QPU topologies:
     - **IonQ Forte Enterprise 1** (`qdice.stitch_qpus`): stitches two 36-qubit
       all-to-all trapped-ion QPUs (`dev0`: 0..35, `dev1`: 36..71) connected
       solely by an entanglement-mediated photonic interconnect `(0, 36)`.
     - **IBM FakeBrisbane** (`qdice.slice_qpu`): wraps `FakeBrisbane` into a
       `qdice.QPUBackend` and slices compact 2-QPU partitions around `(66, 73)`.
  2. Merging calibrated intra-QPU noise (IonQ Forte Enterprise 1 thermal +
     depolarizing + SPAM, or symmetrized `FakeBrisbane` noise) with Q-DICE's
     nonlocal link Kraus channels.
  3. Auditing `qdice.distributed_aware_mapping()` trials for partition
     compliance and minimum nonlocal bridge gate count.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

from qiskit import QuantumCircuit
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)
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
    stitch_qpus,
)
from qdice.qpu_backend import QubitProperties

BRISBANE_COMM_PORTS: Tuple[int, int] = (66, 73)
BRISBANE_NONLOCAL_EDGE: Tuple[int, int] = (66, 73)

_KNOWN_2Q_BASIS_GATES: Tuple[str, ...] = ("rzz", "rxx", "ecr", "cx", "cz")


@dataclass(frozen=True)
class IonQBackendSpecs:
    """
    Published hardware specifications for IonQ Forte Enterprise 1
    (`ionq.qpu.forte-enterprise-1`), IonQ's flagship generally available
    trapped-ion hardware backend (#AQ 36, 36 all-to-all physical qubits).

    Sources: IonQ / Microsoft Azure Quantum hardware target specifications
    for `ionq.qpu.forte-enterprise-1`:
      - 36 trapped-ion Yb-171 qubits with all-to-all intra-QPU connectivity
      - T1 = 10-100 s (conservative 10 s), T2 ~ 1 s
      - 1Q gate time = 135 us, average 1Q fidelity = 99.95% (SPAM-corrected)
      - 2Q gate time = 600 us, average 2Q fidelity = 99.6% (native ZZ gate)
      - SPAM fidelity = 99.61% (readout error = 0.39%)
    """

    backend_name: str = "ionq.qpu.forte-enterprise-1"
    display_name: str = "IonQ Forte Enterprise 1"
    qubits_per_qpu: int = 36
    algorithmic_qubits: int = 36
    t1_s: float = 10.0
    t2_s: float = 1.0
    gate_time_1q_s: float = 135e-6
    gate_time_2q_s: float = 600e-6
    fidelity_1q: float = 0.9995
    fidelity_2q: float = 0.996
    fidelity_spam: float = 0.9961
    basis_gates: Tuple[str, ...] = ("id", "rx", "ry", "rz", "rzz")
    two_qubit_gate: str = "rzz"


IONQ_FORTE_ENTERPRISE_SPECS = IonQBackendSpecs()
IONQ_FORTE_COMM_PORTS: Tuple[int, int] = (0, IONQ_FORTE_ENTERPRISE_SPECS.qubits_per_qpu)
IONQ_FORTE_NONLOCAL_EDGE: Tuple[int, int] = IONQ_FORTE_COMM_PORTS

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
    local_2q_ns: float = 660.0,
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
                hardware_delay_duration(params.t_link_ns, local_2q_ns), 2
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
    local_2q_ns: float = 660.0,
    include_local_noise: bool = True,
) -> Tuple[NoiseModel, dict]:
    """
    Assemble an Aer `NoiseModel` combining intra-QPU noise with Q-DICE's
    nonlocal link noise on `nonlocal_edges` (or pure Q-DICE link noise via
    `build_density_matrix_noise_model()` when `include_local_noise=False`).
    """
    params, link_err, meta = _resolve_link_error(
        link_reference, link_params, local_2q_ns=local_2q_ns
    )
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


def _calibrated_thermal_depol_error(
    t1_s: float,
    t2_s: float,
    gate_time_s: float,
    target_fidelity: float,
    num_qubits: int,
) -> QuantumError:
    """
    Build a `num_qubits`-qubit thermal relaxation error composed with a
    depolarizing channel sized so the combined channel achieves exact average
    gate fidelity `target_fidelity`.
    """
    th_1q = thermal_relaxation_error(t1_s, t2_s, gate_time_s)
    th = th_1q if num_qubits == 1 else th_1q.tensor(th_1q)
    f_th = float(average_gate_fidelity(th.to_quantumchannel()))
    if target_fidelity >= f_th:
        return th
    dim = 2 ** num_qubits
    p_depol = min(max((f_th - target_fidelity) / (f_th - 1.0 / dim), 0.0), 1.0)
    return th.compose(depolarizing_error(p_depol, num_qubits))


def build_ionq_qpu(
    specs: IonQBackendSpecs = IONQ_FORTE_ENTERPRISE_SPECS,
) -> QPUBackend:
    """
    Construct a single monolithic `qdice.QPUBackend` modeling IonQ Forte
    Enterprise 1 (`ionq.qpu.forte-enterprise-1`): 36 all-to-all trapped-ion
    qubits with calibrated coherence, gate, and SPAM parameters.
    """
    n = specs.qubits_per_qpu
    all_to_all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    q_props = QubitProperties(
        t1_us=specs.t1_s * 1e6,
        t2_us=specs.t2_s * 1e6,
        readout_error=round(1.0 - specs.fidelity_spam, 6),
        single_gate_error=round(1.0 - specs.fidelity_1q, 6),
        two_qubit_gate_error=round(1.0 - specs.fidelity_2q, 6),
    )
    return QPUBackend(
        num_qubits=n,
        coupling_map=all_to_all_edges,
        qubit_properties={q: copy.copy(q_props) for q in range(n)},
        basis_gates=specs.basis_gates,
    )


def stitch_ionq_backend(
    n_devices: int = 2,
    specs: IonQBackendSpecs = IONQ_FORTE_ENTERPRISE_SPECS,
) -> QPUBackend:
    """
    Build a distributed multi-QPU IonQ Forte Enterprise 1 system via
    `qdice.stitch_qpus()`, connecting local qubit 0 of each all-to-all QPU.
    """
    if n_devices < 2:
        raise ValueError(f"Distributed IonQ backend requires n_devices >= 2, got {n_devices}.")

    qpus = {f"dev{i}": build_ionq_qpu(specs) for i in range(n_devices)}
    stitch_links = [
        (f"dev{i}", 0, f"dev{j}", 0)
        for i in range(n_devices)
        for j in range(i + 1, n_devices)
    ]
    return stitch_qpus(qpus, stitch_links=stitch_links)


def build_ionq_base_noise_model(
    specs: IonQBackendSpecs = IONQ_FORTE_ENTERPRISE_SPECS,
) -> NoiseModel:
    """
    Build a calibrated Qiskit Aer `NoiseModel` for intra-QPU operations on
    IonQ Forte Enterprise 1 (`rx`/`ry`, virtual noiseless `rz`, `rzz`, SPAM).
    """
    nm = NoiseModel()
    err_1q = _calibrated_thermal_depol_error(
        specs.t1_s, specs.t2_s, specs.gate_time_1q_s, specs.fidelity_1q, num_qubits=1
    )
    err_2q = _calibrated_thermal_depol_error(
        specs.t1_s, specs.t2_s, specs.gate_time_2q_s, specs.fidelity_2q, num_qubits=2
    )
    p_spam = 1.0 - specs.fidelity_spam
    ro_err = ReadoutError([[1.0 - p_spam, p_spam], [p_spam, 1.0 - p_spam]])

    nm.add_all_qubit_quantum_error(err_1q, ["rx", "ry"])
    nm.add_all_qubit_quantum_error(err_2q, [specs.two_qubit_gate])
    nm.add_all_qubit_readout_error(ro_err)
    return nm


def build_ionq_qdice_noise_model(
    link_reference: Optional[str] = "Main_et_al",
    *,
    link_params: Optional[LinkParams] = None,
    specs: IonQBackendSpecs = IONQ_FORTE_ENTERPRISE_SPECS,
    base_noise_model: Optional[NoiseModel] = None,
    nonlocal_edges: Optional[Sequence[Tuple[int, int]]] = None,
    include_local_noise: bool = True,
    require_entanglement_mediated: bool = True,
) -> Tuple[NoiseModel, dict]:
    """
    Assemble an Aer `NoiseModel` for a distributed entanglement-mediated
    system of IonQ Forte Enterprise 1 QPUs.
    """
    if require_entanglement_mediated and (link_params is not None or link_reference is not None):
        resolved = link_params if link_params is not None else get_reference_link_params(link_reference)
        if not isinstance(resolved, EntanglementLinkParams):
            raise ValueError(
                f"Distributed IonQ system requires an Entanglement-Mediated link regime; "
                f"got '{link_reference}' ({type(resolved).__name__})."
            )

    edges = tuple(nonlocal_edges) if nonlocal_edges is not None else ((0, specs.qubits_per_qpu),)
    resolved_base = (
        base_noise_model
        if (base_noise_model is not None or not include_local_noise)
        else build_ionq_base_noise_model(specs)
    )
    nm, meta = build_qdice_noise_model(
        link_reference=link_reference,
        link_params=link_params,
        base_noise_model=resolved_base,
        nonlocal_edges=edges,
        nonlocal_gate_name=specs.two_qubit_gate,
        local_2q_ns=specs.gate_time_2q_s * 1e9,
        include_local_noise=include_local_noise,
    )
    if link_reference is None and link_params is None:
        meta["link_type"] = "IonQ_Local_Baseline_Only"
    meta["hardware_specs"] = {
        "backend_name": specs.backend_name,
        "display_name": specs.display_name,
        "qubits_per_qpu": specs.qubits_per_qpu,
        "algorithmic_qubits": specs.algorithmic_qubits,
        "connectivity": "all-to-all (intra-QPU)",
        "t1_s": specs.t1_s,
        "t2_s": specs.t2_s,
        "gate_time_1q_us": specs.gate_time_1q_s * 1e6,
        "gate_time_2q_us": specs.gate_time_2q_s * 1e6,
        "fidelity_1q": specs.fidelity_1q,
        "fidelity_2q": specs.fidelity_2q,
        "fidelity_spam": specs.fidelity_spam,
        "basis_gates": list(specs.basis_gates),
    }
    return nm, meta


def _infer_two_qubit_gate_name(backend: QPUBackend) -> str:
    """Infer the native two-qubit gate name from a `QPUBackend`'s basis gates."""
    basis = set(backend.basis_gates)
    for candidate in _KNOWN_2Q_BASIS_GATES:
        if candidate in basis:
            return candidate
    return "ecr"


def _infer_comm_ports(backend: QPUBackend) -> Tuple[int, ...]:
    """Infer ordered physical communication ports from `partitions` and `communication_ancillas`."""
    ancilla_set = set(backend.communication_ancillas)
    ordered_ports = []
    idx = 0
    while f"dev{idx}" in backend.partitions:
        part_ports = sorted(set(backend.partitions[f"dev{idx}"]) & ancilla_set)
        if not part_ports:
            raise ValueError(f"Partition 'dev{idx}' has no communication ancilla port.")
        ordered_ports.append(part_ports[0])
        idx += 1
    return tuple(ordered_ports) if ordered_ports else BRISBANE_COMM_PORTS


def audit_mapped_circuit(
    circuit: QuantumCircuit,
    sliced_backend: QPUBackend,
    two_qubit_gate_name: Optional[str] = None,
) -> dict:
    """Count nonlocal, local, and illegal cross-boundary two-qubit gates."""
    gate_name = two_qubit_gate_name or _infer_two_qubit_gate_name(sliced_backend)
    nonlocal_sets = {frozenset(e) for e in sliced_backend.nonlocal_edges}
    active = [set(qs) for lbl, qs in sliced_backend.partitions.items() if lbl != "unused"]
    nonlocal_2q = local_2q = illegal_2q = 0
    for inst in circuit.data:
        if inst.operation.name != gate_name:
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
    comm_ports: Optional[Sequence[int]] = None,
    two_qubit_gate_name: Optional[str] = None,
    num_trials: int = 20,
    seed: int = 123456789,
) -> Tuple[MappingResult, dict]:
    """
    Map a dQFT circuit via `qdice.distributed_aware_mapping()` across
    `num_trials` iterations, preferring zero-bridge-SWAP compliant layouts.
    """
    resolved_ports = tuple(comm_ports) if comm_ports is not None else _infer_comm_ports(sliced_backend)
    resolved_2q_gate = two_qubit_gate_name or _infer_two_qubit_gate_name(sliced_backend)

    v_parts: Dict[int, str] = {}
    comm_anc: Dict[int, int] = {}
    for idx, q in enumerate(circuit.qubits):
        _, reg_info = circuit.find_bit(q)
        rname, ridx = reg_info[0][0].name, reg_info[0][1]
        if rname == "q_comm":
            v_parts[idx] = f"dev{ridx}"
            comm_anc[idx] = resolved_ports[ridx]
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

        audit = audit_mapped_circuit(cand.circuit, sliced_backend, two_qubit_gate_name=resolved_2q_gate)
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
