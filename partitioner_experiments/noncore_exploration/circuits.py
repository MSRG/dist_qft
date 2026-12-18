"""Exact non-core QFT circuit builders, transpilers, converters, and invariants."""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any

import numpy as np
from pytket import OpType
from pytket.circuit import Circuit as PytketCircuit
from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
from pytket.passes import RebaseCustom, SquashCustom
from pytket_dqc_cpp.utils import DQCPass, dqc_gateset_predicate
from pytket_dqc_cpp.utils.gateset import (
    dqc_1_qubit,
    dqc_gateset,
    tk1_to_euler,
    tk2_to_cu1,
)
from qiskit import QuantumCircuit as QiskitCircuit
from qiskit import transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes import ElidePermutations
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

SEED = 56426435

VARIANTS = (
    "qiskit_opt1_fwd",
    "qiskit_opt1_rev",
    "qiskit_opt3_no_elide",
    "pytket_dqc_exact",
)


def get_core_qft_qiskit(num_qubits: int) -> QiskitCircuit:
    """Build core QFT circuit (no ending SWAPs) matching main_few_qpus.py."""
    circ = QiskitCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):
        # disqco circuit extraction only works for u gates
        circ.u(np.pi / 2, 0, np.pi, num_qubits - 1 - i)
        for j in range(i + 1, num_qubits):
            circ.cp(np.pi / 2 ** (j - i), num_qubits - 1 - i, num_qubits - 1 - j)
    return circ


def get_core_qft_pytket(num_qubits: int) -> PytketCircuit:
    """Build core QFT circuit (no ending SWAPs) matching main_few_qpus.py."""
    circ = PytketCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):
        circ.H(num_qubits - 1 - i)
        for j in range(i + 1, num_qubits):
            circ.CU1(1 / 2 ** (j - i), num_qubits - 1 - i, num_qubits - 1 - j)
    return circ


def get_noncore_qft_qiskit(
    num_qubits: int, reverse_swap_args: bool = False
) -> QiskitCircuit:
    """Build non-core QFT circuit (core QFT + ending bit-reversal SWAPs)."""
    circ = get_core_qft_qiskit(num_qubits)
    for i in range(num_qubits // 2):
        if reverse_swap_args:
            circ.swap(num_qubits - 1 - i, i)
        else:
            circ.swap(i, num_qubits - 1 - i)
    return circ


def get_noncore_qft_pytket(
    num_qubits: int, reverse_swap_args: bool = False
) -> PytketCircuit:
    """Build non-core QFT circuit (core QFT + ending bit-reversal SWAPs)."""
    circ = get_core_qft_pytket(num_qubits)
    for i in range(num_qubits // 2):
        if reverse_swap_args:
            circ.SWAP(num_qubits - 1 - i, i)
        else:
            circ.SWAP(i, num_qubits - 1 - i)
    return circ


def transpile_qiskit_exact(
    circuit: QiskitCircuit, opt_level: int = 1, seed: int = SEED
) -> QiskitCircuit:
    """Transpile Qiskit circuit to ['u', 'cp'] with zero approximation and zero SWAP elision."""
    if opt_level <= 1:
        return transpile(
            circuit,
            basis_gates=["u", "cp"],
            optimization_level=opt_level,
            approximation_degree=1.0,
            seed_transpiler=seed,
        )

    pm = generate_preset_pass_manager(
        optimization_level=opt_level,
        basis_gates=["u", "cp"],
        approximation_degree=1.0,
        seed_transpiler=seed,
    )
    for stage in (pm.init, pm.optimization):
        if stage is None:
            continue
        new_tasks = []
        for task in stage._tasks:
            if isinstance(task, list):
                filtered = [p for p in task if not isinstance(p, ElidePermutations)]
                if filtered:
                    new_tasks.append(filtered)
            elif not isinstance(task, ElidePermutations):
                new_tasks.append(task)
        stage._tasks = new_tasks
    return pm.run(circuit)


def _strip_exact_zero_rz(circ: PytketCircuit) -> PytketCircuit:
    """Remove only exact-zero Rz gates without ever touching CU1 gates."""
    clean = PytketCircuit(circ.n_qubits, name=circ.name)
    for cmd in circ.get_commands():
        if cmd.op.type == OpType.Rz:
            angle = float(cmd.op.params[0]) % 2.0
            if math.isclose(angle, 0.0, abs_tol=1e-12) or math.isclose(
                angle, 2.0, abs_tol=1e-12
            ):
                continue
        clean.add_gate(cmd.op, cmd.qubits)
    clean.add_phase(circ.phase)
    return clean


def transpile_pytket_exact(circuit: PytketCircuit) -> PytketCircuit:
    """Transpile Pytket QFT+SWAP circuit to DQC gateset without dropping small CU1 gates.

    Applies DQCPass() ONLY to a standalone 2-qubit SWAP(0, 1) template (which only has
    angle 1.0), substitutes each SWAP, squashes 1-qubit gates, and strips only
    exact-zero Rz gates. Never invokes RemoveRedundancies on the full circuit.
    """
    swap_tmpl = PytketCircuit(2)
    swap_tmpl.SWAP(0, 1)
    DQCPass().apply(swap_tmpl)
    swap_cmds = swap_tmpl.get_commands()

    out = PytketCircuit(circuit.n_qubits, name=circuit.name)
    for cmd in circuit.get_commands():
        if cmd.op.type == OpType.SWAP:
            q0, q1 = cmd.qubits
            qmap = {swap_tmpl.qubits[0]: q0, swap_tmpl.qubits[1]: q1}
            for sc in swap_cmds:
                out.add_gate(sc.op, [qmap[q] for q in sc.qubits])
        else:
            out.add_gate(cmd.op, cmd.qubits)
    out.add_phase(circuit.phase + swap_tmpl.phase * sum(1 for c in circuit.get_commands() if c.op.type == OpType.SWAP))
    SquashCustom(dqc_1_qubit, tk1_to_euler).apply(out)
    return _strip_exact_zero_rz(out)


def qiskit_ucp_to_pytket_dqc(qc: QiskitCircuit) -> PytketCircuit:
    """Convert Qiskit [u, cp] circuit to Pytket {H, Rz, CU1} 1-to-1 without dropping CU1s."""
    tk = qiskit_to_tk(qc)
    RebaseCustom(dqc_gateset, tk2_to_cu1, tk1_to_euler).apply(tk)
    SquashCustom(dqc_1_qubit, tk1_to_euler).apply(tk)
    return _strip_exact_zero_rz(tk)


def pytket_dqc_to_qiskit_ucp(tk: PytketCircuit) -> QiskitCircuit:
    """Convert Pytket {H, Rz, CU1} circuit directly to Qiskit [u, cp] 1-to-1 (no 2q doubling)."""
    qc = QiskitCircuit(tk.n_qubits, name=tk.name or "$$QFT$$")
    for cmd in tk.get_commands():
        op_type = cmd.op.type
        qidx = [q.index[0] for q in cmd.qubits]
        if op_type == OpType.CU1:
            qc.cp(float(cmd.op.params[0]) * np.pi, qidx[0], qidx[1])
        elif op_type == OpType.H:
            qc.u(np.pi / 2, 0.0, np.pi, qidx[0])
        elif op_type == OpType.Rz:
            qc.u(0.0, 0.0, float(cmd.op.params[0]) * np.pi, qidx[0])
        else:
            raise ValueError(f"Unexpected Pytket op in DQC circuit: {op_type}")
    return qc


def _extract_2q_angles_half_turns(circ: Any, framework: str) -> list[float]:
    """Return list of 2-qubit CP/CU1 rotation angles in half-turns (units of pi)."""
    angles: list[float] = []
    if framework == "qiskit":
        for inst in circ.data:
            if inst.operation.num_qubits == 2:
                if inst.operation.name != "cp":
                    raise AssertionError(f"Unexpected 2q gate in Qiskit circuit: {inst.operation.name}")
                angles.append(float(inst.operation.params[0]) / np.pi)
    elif framework == "pytket":
        for cmd in circ.get_commands():
            if len(cmd.qubits) == 2:
                if cmd.op.type != OpType.CU1:
                    raise AssertionError(f"Unexpected 2q gate in Pytket circuit: {cmd.op.type}")
                angles.append(float(cmd.op.params[0]))
    else:
        raise ValueError(f"Unknown framework: {framework}")
    return angles


def _expected_angle_multiset(num_qubits: int) -> Counter[int]:
    """Expected multiset keyed by denominator exponent k where angle = 1 / 2^k half-turns.

    k=0 represents angle = 1.0 half-turn (pi radians, from decomposed SWAPs).
    k=1..n-1 represents core QFT CP/CU1 angle 1 / 2^k half-turns (pi / 2^k radians).
    """
    expected: Counter[int] = Counter()
    expected[0] = 3 * (num_qubits // 2)
    for k in range(1, num_qubits):
        expected[k] += num_qubits - k
    return expected


def assert_exact_noncore_qft_invariants(
    circ: Any,
    num_qubits: int,
    framework: str,
    allow_pytket_eps_clamp: bool = False,
) -> dict[str, Any]:
    """Verify exact gateset, 2-qubit gate count, angle multiset, and no SWAP elision."""
    expected_2q = num_qubits * (num_qubits - 1) // 2 + 3 * (num_qubits // 2)
    if framework == "qiskit":
        ops = {k: int(v) for k, v in circ.count_ops().items()}
        unexpected = set(ops.keys()) - {"u", "cp"}
        assert not unexpected, f"Unexpected Qiskit gates: {unexpected}"
        assert circ.num_qubits == num_qubits
        if circ.layout is not None and circ.layout.final_layout is not None:
            final_idx = circ.layout.final_index_layout()
            assert final_idx == list(range(num_qubits)), (
                f"SWAP elision detected in Qiskit final_layout: {final_idx}"
            )
        actual_2q = ops.get("cp", 0)
        total_1q = ops.get("u", 0)
    elif framework == "pytket":
        assert dqc_gateset_predicate.verify(circ), "Circuit failed dqc_gateset_predicate"
        assert circ.n_qubits == num_qubits
        perm = circ.implicit_qubit_permutation()
        assert all(k == v for k, v in perm.items()), (
            f"Implicit permutation detected in Pytket circuit: {perm}"
        )
        ops = Counter(cmd.op.type.name for cmd in circ.get_commands())
        actual_2q = ops.get("CU1", 0)
        total_1q = ops.get("H", 0) + ops.get("Rz", 0)
        ops = {k: int(v) for k, v in ops.items()}
    else:
        raise ValueError(f"Unknown framework: {framework}")

    assert actual_2q == expected_2q, (
        f"2q gate count mismatch ({framework}, n={num_qubits}): "
        f"got {actual_2q}, expected {expected_2q}"
    )

    angles = _extract_2q_angles_half_turns(circ, framework)
    observed: Counter[int] = Counter()
    clamped_zeros = 0
    for a in angles:
        a_mod = a % 2.0
        if math.isclose(a_mod, 1.0, abs_tol=1e-12):
            observed[0] += 1
        elif a_mod == 0.0:
            if not allow_pytket_eps_clamp:
                raise AssertionError(f"Zero-angle 2q gate found: {a}")
            clamped_zeros += 1
        else:
            k_float = -math.log2(a_mod)
            k = round(k_float)
            assert math.isclose(a_mod, 2.0 ** (-k), rel_tol=1e-9, abs_tol=1e-15), (
                f"Unexpected 2q rotation angle (half-turns): {a}"
            )
            observed[k] += 1

    expected_multiset = _expected_angle_multiset(num_qubits)
    if allow_pytket_eps_clamp:
        # pytket clamps CU1 angles < ~1e-11 half-turns (k >= 37) to 0.0 while keeping the gate.
        expected_clamped = sum(
            expected_multiset.pop(k, 0) for k in list(expected_multiset) if k >= 37
        )
        assert clamped_zeros == expected_clamped, (
            f"Clamped-zero CU1 count mismatch ({framework}, n={num_qubits}): "
            f"got {clamped_zeros}, expected {expected_clamped}"
        )
    assert observed == expected_multiset, (
        f"Angle multiset mismatch ({framework}, n={num_qubits}): "
        f"diff={dict(expected_multiset - observed)} extra={dict(observed - expected_multiset)}"
    )

    return {
        "framework": framework,
        "num_qubits": num_qubits,
        "ops": ops,
        "two_qubit_gates": actual_2q,
        "one_qubit_gates": total_1q,
        "expected_two_qubit_gates": expected_2q,
        "clamped_zeros_pytket_eps": clamped_zeros,
        "passed": True,
    }


def verify_unitary_equivalence(
    circ: Any, num_qubits: int, framework: str
) -> float:
    """Compute |Tr(U_ref^dag U)| / 2^n against exact reference QFT+SWAP (small n <= 8)."""
    if framework == "qiskit":
        u_ref = Operator(get_noncore_qft_qiskit(num_qubits, False)).data
        u_cur = Operator(circ).data
    elif framework == "pytket":
        u_ref = get_noncore_qft_pytket(num_qubits, False).get_unitary()
        u_cur = circ.get_unitary()
    else:
        raise ValueError(f"Unknown framework: {framework}")
    fidelity = float(np.abs(np.trace(u_ref.conj().T @ u_cur)) / (2**num_qubits))
    assert math.isclose(fidelity, 1.0, abs_tol=1e-11), (
        f"Unitary equivalence failed ({framework}, n={num_qubits}): fidelity={fidelity}"
    )
    return fidelity


def build_transpiled_pair(
    num_qubits: int, variant: str, seed: int = SEED
) -> tuple[QiskitCircuit, PytketCircuit, dict[str, Any]]:
    """Build exact (Qiskit [u,cp], Pytket {H,Rz,CU1}) circuit pair for a transpiler variant."""
    if variant == "qiskit_opt1_fwd":
        qc_raw = get_noncore_qft_qiskit(num_qubits, reverse_swap_args=False)
        qc_disqco = transpile_qiskit_exact(qc_raw, opt_level=1, seed=seed)
        tk_pytket = qiskit_ucp_to_pytket_dqc(qc_disqco)
        source_transpiler = "qiskit"
    elif variant == "qiskit_opt1_rev":
        qc_raw = get_noncore_qft_qiskit(num_qubits, reverse_swap_args=True)
        qc_disqco = transpile_qiskit_exact(qc_raw, opt_level=1, seed=seed)
        tk_pytket = qiskit_ucp_to_pytket_dqc(qc_disqco)
        source_transpiler = "qiskit"
    elif variant == "qiskit_opt3_no_elide":
        qc_raw = get_noncore_qft_qiskit(num_qubits, reverse_swap_args=False)
        qc_disqco = transpile_qiskit_exact(qc_raw, opt_level=3, seed=seed)
        tk_pytket = qiskit_ucp_to_pytket_dqc(qc_disqco)
        source_transpiler = "qiskit"
    elif variant == "pytket_dqc_exact":
        tk_raw = get_noncore_qft_pytket(num_qubits, reverse_swap_args=False)
        tk_pytket = transpile_pytket_exact(tk_raw)
        qc_disqco = pytket_dqc_to_qiskit_ucp(tk_pytket)
        source_transpiler = "pytket"
    else:
        raise ValueError(f"Unknown transpiler variant: {variant}")

    qk_info = assert_exact_noncore_qft_invariants(
        qc_disqco,
        num_qubits,
        "qiskit",
        allow_pytket_eps_clamp=(source_transpiler == "pytket"),
    )
    tk_info = assert_exact_noncore_qft_invariants(
        tk_pytket,
        num_qubits,
        "pytket",
        allow_pytket_eps_clamp=True,
    )
    stats = {
        "variant": variant,
        "source_transpiler": source_transpiler,
        "num_qubits": num_qubits,
        "qiskit_ops": qk_info["ops"],
        "pytket_ops": tk_info["ops"],
        "two_qubit_gates": qk_info["two_qubit_gates"],
        "qiskit_depth": qc_disqco.depth(),
        "pytket_depth": tk_pytket.depth(),
    }
    return qc_disqco, tk_pytket, stats


def run_pitfall_audit(
    qubit_counts: list[int] | None = None,
    unitary_check_counts: list[int] | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Audit both naive transpiler pitfalls and all exact transpiler invariants."""
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    if qubit_counts is None:
        qubit_counts = [8, 16, 24, 32, 40, 48]
    if unitary_check_counts is None:
        unitary_check_counts = [4, 6, 8]

    pitfalls: list[dict[str, Any]] = []
    exact_checks: list[dict[str, Any]] = []
    unitary_checks: list[dict[str, Any]] = []

    for n in qubit_counts:
        expected_2q = n * (n - 1) // 2 + 3 * (n // 2)
        core_2q = n * (n - 1) // 2

        # Pitfall 1: Vanilla DQCPass() drops small CU1 gates
        tk_vanilla = get_noncore_qft_pytket(n, False)
        DQCPass().apply(tk_vanilla)
        cu1_vanilla = sum(1 for c in tk_vanilla.get_commands() if c.op.type == OpType.CU1)
        pitfalls.append(
            {
                "num_qubits": n,
                "pitfall": "vanilla_pytket_DQCPass",
                "expected_2q": expected_2q,
                "actual_2q": cu1_vanilla,
                "dropped_or_elided_2q": expected_2q - cu1_vanilla,
                "note": "RemoveRedundancies drops CU1(1/2^k) for k>=37",
            }
        )

        # Pitfall 2: Vanilla Qiskit opt=2 and opt=3 elide all ending SWAPs
        qc_raw = get_noncore_qft_qiskit(n, False)
        for opt in (2, 3):
            qc_elided = transpile(
                qc_raw,
                basis_gates=["u", "cp"],
                optimization_level=opt,
                approximation_degree=1.0,
                seed_transpiler=seed,
            )
            cp_elided = int(qc_elided.count_ops().get("cp", 0))
            pitfalls.append(
                {
                    "num_qubits": n,
                    "pitfall": f"vanilla_qiskit_opt{opt}",
                    "expected_2q": expected_2q,
                    "actual_2q": cp_elided,
                    "dropped_or_elided_2q": expected_2q - cp_elided,
                    "core_2q": core_2q,
                    "note": "ElidePermutations removes all SWAPs into final_layout",
                }
            )

        # Pitfall 3: Naive transpile(tk_to_qiskit(...), ['u', 'cp']) doubles 2q gates
        tk_exact = transpile_pytket_exact(get_noncore_qft_pytket(n, False))
        qc_doubled = transpile(
            tk_to_qiskit(tk_exact),
            basis_gates=["u", "cp"],
            optimization_level=0,
            seed_transpiler=seed,
        )
        cp_doubled = int(qc_doubled.count_ops().get("cp", 0))
        pitfalls.append(
            {
                "num_qubits": n,
                "pitfall": "naive_transpile_tk_to_qiskit",
                "expected_2q": expected_2q,
                "actual_2q": cp_doubled,
                "doubled_extra_2q": cp_doubled - expected_2q,
                "note": "Qiskit BasisTranslator decomposes cu1 via cx into 2 cp gates",
            }
        )

        # Exact variants
        for variant in VARIANTS:
            qc_disqco, tk_pytket, stats = build_transpiled_pair(n, variant, seed=seed)
            stats["passed"] = True
            exact_checks.append(stats)

    for n in unitary_check_counts:
        for variant in VARIANTS:
            qc_disqco, tk_pytket, _ = build_transpiled_pair(n, variant, seed=seed)
            fid_qk = verify_unitary_equivalence(qc_disqco, n, "qiskit")
            fid_tk = verify_unitary_equivalence(tk_pytket, n, "pytket")
            unitary_checks.append(
                {
                    "num_qubits": n,
                    "variant": variant,
                    "qiskit_fidelity": fid_qk,
                    "pytket_fidelity": fid_tk,
                    "passed": True,
                }
            )

    return {
        "seed": seed,
        "all_exact_passed": all(r["passed"] for r in exact_checks)
        and all(r["passed"] for r in unitary_checks),
        "pitfalls": pitfalls,
        "exact_checks": exact_checks,
        "unitary_checks": unitary_checks,
    }
