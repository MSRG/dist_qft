"""
Benchmark circuit generation for empirically measuring distributed QFT fidelity.

For a fixed number of qubits n >= 2, this builds one circuit per computational
basis input |x> (x = 0 .. 2**n - 1) that:

  1. Prepares |x> with X (or rx(pi)) gates.
  2. Applies the distributed QFT (`qft_circuit_dist` or `qft_circuit_dist_naive`).
  3. Applies the *exact* phase corrections that analytically invert the QFT
     for the known input x (rather than re-running an inverse QFT circuit).
  4. Measures every data qubit.

Because step 3 undoes the transform analytically, an ideal (noiseless)
execution of any of these circuits always returns the all-zero bitstring.
"""

from __future__ import annotations

import math
from math import pi

from qiskit import ClassicalRegister, QuantumCircuit

from .circuit import (
    DIST_QFT_BUILDERS,
    allocate_device_registers,
    default_device_size,
)


def _prepare_basis_state(qc: QuantumCircuit, x: int, n_qubits: int) -> None:
    """Apply X gates so the first n_qubits data qubits encode |x>."""
    x_bits = [int(bit) for bit in f"{x:0>{n_qubits}b}"]
    for i, bit in enumerate(x_bits):
        if bit == 1:
            qc.x(i)


def _apply_exact_inverse_qft_phase_correction(qc: QuantumCircuit, x: int, n_qubits: int) -> None:
    """
    Apply the analytic inverse-QFT rotation for a known input x, so that an
    ideal execution collapses back to the all-zero bitstring.
    """
    for i, j in zip(range(n_qubits), range(n_qubits - 1, -1, -1)):
        angle = pi * x / 2 ** j
        qc.rz(-angle, i)
        qc.h(i)


def generate_compute_uncompute_circuits(
    n_qubits: int,
    n_devices: int,
    device_size: int | None = None,
    method: str = "gate_packed",
) -> list[QuantumCircuit]:
    """
    Generate the full family of compute-uncompute benchmark circuits for a
    given qubit count (n_qubits >= 2) and device partition.

    Args:
        n_qubits: number of logical qubits under test (must be >= 2).
        n_devices: number of devices to distribute the QFT across.
        device_size: data qubits per device (defaults to a balanced ceiling split).
        method: partitioning scheme, either ``"gate_packed"`` (default) or
            ``"naive"``.

    Returns:
        A list of 2**n_qubits QuantumCircuits, one per computational basis
        input, each with quantum registers `dev0`, `dev1`, ..., `q_comm`
        and classical registers `cl_comm` (mid-circuit feed-forward) and
        `meas` (final measurement, one bit per logical qubit).
    """
    if n_qubits < 2:
        raise ValueError(f"Distributed QFT benchmarks require n_qubits >= 2, got {n_qubits}.")
    if method not in DIST_QFT_BUILDERS:
        raise ValueError(
            f"Unknown method '{method}'. Expected one of {sorted(DIST_QFT_BUILDERS)}."
        )

    dev_size = device_size if device_size is not None else default_device_size(n_qubits, n_devices)
    builder = DIST_QFT_BUILDERS[method]
    dist_qft = builder(n_qubits, n_devices, dev_size)
    circuits = []

    for x in range(2 ** n_qubits):
        c = ClassicalRegister(1, "cl_comm")
        qc = QuantumCircuit(c)
        allocate_device_registers(qc, n_qubits, n_devices, dev_size)
        qc.add_register(ClassicalRegister(n_qubits, "meas"))

        _prepare_basis_state(qc, x, n_qubits)
        qc.barrier()
        qc = qc.compose(dist_qft, qubits=range(n_qubits + n_devices))
        qc.barrier()

        _apply_exact_inverse_qft_phase_correction(qc, x, n_qubits)
        qc.barrier()

        for i in range(n_qubits):
            qc.measure(i, i + 1)

        circuits.append(qc)

    return circuits


def generate_default_benchmark_suite(
    n_devices: int = 2,
    qubit_sizes: range = range(2, 8),
    device_size_by_qubits: dict[int, int] | None = None,
    method: str = "gate_packed",
) -> dict[int, list[QuantumCircuit]]:
    """
    Generate compute-uncompute circuit families for each qubit count in `qubit_sizes`.

    Args:
        n_devices: number of devices to distribute each QFT across.
        qubit_sizes: iterable of qubit counts (each >= 2) to generate circuits for.
        device_size_by_qubits: optional override for qubit-count -> device-size.
        method: partitioning scheme, either ``"gate_packed"`` (default) or
            ``"naive"``.

    Returns:
        Dict mapping n_qubits -> list of benchmark circuits for that size.
    """
    mapping = device_size_by_qubits or {}
    return {
        n: generate_compute_uncompute_circuits(
            n, n_devices, mapping.get(n, default_device_size(n, n_devices)), method=method
        )
        for n in qubit_sizes
    }


def _uses_ionq_basis(
    tdist_qft: QuantumCircuit,
    basis_gates: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """Return True if the transpiled circuit targets IonQ's (rx, ry, rz, rzz) basis."""
    if basis_gates is not None:
        bset = set(basis_gates)
        return "rx" in bset and "ry" in bset and "sx" not in bset
    ops = set(tdist_qft.count_ops().keys())
    if "rzz" in ops or "rx" in ops or "ry" in ops:
        return "sx" not in ops
    return False


def build_transpiled_compute_uncompute_batch(
    n_qubits: int,
    tdist_qft: QuantumCircuit,
    basis_gates: tuple[str, ...] | list[str] | None = None,
) -> list[QuantumCircuit]:
    """
    Build all 2**n_qubits native compute-uncompute circuits from one mapped core.

      - IonQ Forte Enterprise 1 (`rx`, `ry`, `rz`, `rzz`):
          * Input prep: `rx(pi)` for each 1-bit of x.
          * Analytic inverse `rz(-angle); h` == `rz(pi - angle); ry(pi/2)`.
      - IBM Eagle r3 (`x`, `sx`, `rz`, `ecr`):
          * Input prep: `x` for each 1-bit of x.
          * Analytic inverse `rz(-angle); h` == `rz(-angle + pi/2); sx; rz(pi/2)`.
    """
    ionq_basis = _uses_ionq_basis(tdist_qft, basis_gates=basis_gates)
    phys_in = tdist_qft.layout.initial_index_layout(filter_ancillas=True)[:n_qubits]
    phys_out = tdist_qft.layout.final_index_layout(filter_ancillas=True)[:n_qubits]
    num_phys = tdist_qft.num_qubits
    cl_comm = tdist_qft.cregs[0]

    circuits: list[QuantumCircuit] = []
    for x in range(2 ** n_qubits):
        qc = QuantumCircuit(num_phys)
        qc.add_register(ClassicalRegister(len(cl_comm), cl_comm.name))
        meas_reg = ClassicalRegister(n_qubits, "meas")
        qc.add_register(meas_reg)

        for i in range(n_qubits):
            if (x >> (n_qubits - 1 - i)) & 1:
                if ionq_basis:
                    qc.rx(math.pi, phys_in[i])
                else:
                    qc.x(phys_in[i])
        qc.barrier(phys_in)

        qc.compose(tdist_qft, qubits=range(num_phys), clbits=[0], inplace=True)
        qc.barrier(phys_out)

        for i, j in zip(range(n_qubits), range(n_qubits - 1, -1, -1)):
            angle = math.pi * x / (2 ** j)
            q = phys_out[i]
            if ionq_basis:
                qc.rz(math.pi - angle, q)
                qc.ry(math.pi / 2.0, q)
            else:
                qc.rz(-angle + math.pi / 2.0, q)
                qc.sx(q)
                qc.rz(math.pi / 2.0, q)
        qc.barrier(phys_out)

        for i in range(n_qubits):
            qc.measure(phys_out[i], meas_reg[i])
        circuits.append(qc)
    return circuits
