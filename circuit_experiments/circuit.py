"""
Core distributed Quantum Fourier Transform (QFT) circuit construction and
e-bit pair primitives.

The construction follows Vernec (2025): the QFT is decomposed into local
QFT stages on each device plus remote controlled-phase rotations between
qubits on different devices. Remote controlled-phase gates are implemented
by teleporting the control qubit's state onto a communication qubit on the
target device (via the cat-entangler gadget), applying the phase rotations
locally, and then disentangling (via the cat-disentangler gadget).
"""

from __future__ import annotations

from math import pi

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def default_device_size(n_qubits: int, n_devices: int = 2) -> int:
    """Return the balanced ceiling split of `n_qubits` across `n_devices`."""
    return (n_qubits + n_devices - 1) // n_devices


def allocate_device_registers(
    qc: QuantumCircuit,
    n_qubits: int,
    n_devices: int,
    device_size: int,
) -> None:
    """Add `dev0`, `dev1`, ..., and `q_comm` quantum registers to `qc`."""
    full_devices = min(n_qubits // device_size, n_devices)
    remainder = n_qubits % device_size

    for i in range(full_devices):
        qc.add_register(QuantumRegister(device_size, f"dev{i}"))

    if full_devices < n_devices and remainder > 0:
        qc.add_register(QuantumRegister(remainder, f"dev{full_devices}"))

    qc.add_register(QuantumRegister(n_devices, "q_comm"))


def _apply_cat_entangler(qc: QuantumCircuit, ctrl, comm_src, comm_dst, clbit) -> None:
    """Append the cat-entangler gadget in place onto `qc`."""
    qc.h(comm_src)
    qc.cx(comm_src, comm_dst)
    qc.cx(ctrl, comm_src)
    qc.measure(comm_src, clbit)
    with qc.if_test((clbit, 1)):
        qc.x(comm_src)
        qc.x(comm_dst)


def _apply_cat_disentangler(qc: QuantumCircuit, ctrl, comm_dst, clbit) -> None:
    """Append the cat-disentangler gadget in place onto `qc`."""
    qc.h(comm_dst)
    qc.measure(comm_dst, clbit)
    with qc.if_test((clbit, 1)):
        qc.z(ctrl)
        qc.x(comm_dst)


def cat_entangler() -> QuantumCircuit:
    """
    Build the standalone 3-qubit cat-entangler gadget.

    Qubit roles (in circuit order):
        q0 - control qubit, local to the source device
        q1 - communication qubit on the source device (local half of the e-bit)
        q2 - communication qubit on the target device (remote half of the e-bit)
    """
    q_reg = QuantumRegister(3)
    cl_reg = ClassicalRegister(1, name="ClComm")
    cat_qc = QuantumCircuit(q_reg, cl_reg)
    _apply_cat_entangler(cat_qc, q_reg[0], q_reg[1], q_reg[2], cl_reg[0])
    return cat_qc


def cat_disentangler() -> QuantumCircuit:
    """
    Build the standalone 2-qubit cat-disentangler gadget.

    Qubit roles (in circuit order):
        q0 - control qubit, local to the source device
        q1 - communication qubit on the target device (remote half of the e-bit)
    """
    q_reg = QuantumRegister(2)
    cl_reg = ClassicalRegister(1, name="ClComm")
    uncat_qc = QuantumCircuit(q_reg, cl_reg)
    _apply_cat_disentangler(uncat_qc, q_reg[0], q_reg[1], cl_reg[0])
    return uncat_qc


def qft_circuit_dist(n_qubits: int, n_devices: int, device_size: int) -> QuantumCircuit | None:
    """
    Build a gate-packed distributed QFT circuit spread across multiple devices.

    Qubits are packed greedily into `n_devices` registers named `dev0`,
    `dev1`, ... each of size `device_size` (the final populated device may
    hold fewer qubits if `n_qubits` doesn't divide evenly). One additional
    communication qubit is allocated per device in a shared `q_comm`
    register.

    Returns None (and prints a message) if `n_qubits` exceeds
    `n_devices * device_size`.
    """
    if n_qubits > n_devices * device_size:
        print("not enough device space")
        return None

    c = ClassicalRegister(1, "cl_comm")
    qc = QuantumCircuit(c)
    allocate_device_registers(qc, n_qubits, n_devices, device_size)
    q_comm = qc.qregs[-1]

    for dev_idx, qreg in enumerate(qc.qregs[:-1]):
        for i, idx_qubit in enumerate(qreg):
            angle_coeff = 1
            qc.h(idx_qubit)

            # Local controlled-phase rotations to later qubits on the same device.
            for next_qubit in qreg[i + 1:]:
                qc.cp(pi / (2 ** angle_coeff), idx_qubit, next_qubit)
                angle_coeff += 1

            # Remote controlled-phase rotations packed into one e-bit per target device.
            for later_dev_idx, later_dev in enumerate(qc.qregs[dev_idx + 1:-1], dev_idx + 1):
                _apply_cat_entangler(qc, idx_qubit, q_comm[dev_idx], q_comm[later_dev_idx], c[0])
                for other_qubit in later_dev:
                    qc.cp(pi / (2 ** angle_coeff), q_comm[later_dev_idx], other_qubit)
                    angle_coeff += 1
                _apply_cat_disentangler(qc, idx_qubit, q_comm[later_dev_idx], c[0])

    return qc


def qft_circuit_dist_naive(
    n_qubits: int, n_devices: int, device_size: int
) -> QuantumCircuit | None:
    """
    Build a naively partitioned distributed QFT circuit (Section VI-A of
    Vernec et al., 2026; Yimsiriwattana & Lomonaco, 2004).

    Unlike `qft_circuit_dist` (which packs all remote controlled-phase gates
    from a given control qubit to a target device into a single e-bit), this
    naive construction consumes a fresh cat-entangler / cat-disentangler
    e-bit pair for *each* individual non-local controlled-phase gate.

    Returns None (and prints a message) if `n_qubits` exceeds
    `n_devices * device_size`.
    """
    if n_qubits > n_devices * device_size:
        print("not enough device space")
        return None

    c = ClassicalRegister(1, "cl_comm")
    qc = QuantumCircuit(c)
    allocate_device_registers(qc, n_qubits, n_devices, device_size)
    q_comm = qc.qregs[-1]

    for dev_idx, qreg in enumerate(qc.qregs[:-1]):
        for i, idx_qubit in enumerate(qreg):
            angle_coeff = 1
            qc.h(idx_qubit)

            # Local controlled-phase rotations to later qubits on the same device.
            for next_qubit in qreg[i + 1:]:
                qc.cp(pi / (2 ** angle_coeff), idx_qubit, next_qubit)
                angle_coeff += 1

            # Naive remote controlled-phase rotations: one e-bit per non-local gate.
            for later_dev_idx, later_dev in enumerate(qc.qregs[dev_idx + 1:-1], dev_idx + 1):
                for other_qubit in later_dev:
                    _apply_cat_entangler(qc, idx_qubit, q_comm[dev_idx], q_comm[later_dev_idx], c[0])
                    qc.cp(pi / (2 ** angle_coeff), q_comm[later_dev_idx], other_qubit)
                    angle_coeff += 1
                    _apply_cat_disentangler(qc, idx_qubit, q_comm[later_dev_idx], c[0])

    return qc


DIST_QFT_BUILDERS = {
    "gate_packed": qft_circuit_dist,
    "naive": qft_circuit_dist_naive,
}
