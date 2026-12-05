"""
Small standalone demos for e-bit gadgets, distributed QFT circuits, and
Q-DICE layout mapping on IBM FakeBrisbane.

Run with:
    uv run python scripts/demos.py ebit
    uv run python scripts/demos.py qft --n-qubits 4 --device-size 2
    uv run python scripts/demos.py layout --n-qubits 4 --num-trials 20 --no-draw
"""

from __future__ import annotations

import argparse

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from qdice.utils import describe_backend, draw_backend_graph

from dqft import cat_disentangler, cat_entangler, default_device_size, qft_circuit_dist
from dqft.qdice_adapter import (
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    wrap_qiskit_backend,
)


def _run_ebit_demo() -> None:
    control = QuantumRegister(1, name="Control")
    comm = QuantumRegister(2, name="Comm")
    target = QuantumRegister(1, name="Target")
    creg = ClassicalRegister(1, name="ClComm")

    qc = QuantumCircuit(control, comm, target, creg)
    qc = qc.compose(cat_entangler(), range(3), clbits=[creg[0]])
    qc.cx(2, 3)
    qc = qc.compose(cat_disentangler(), [control[0], comm[1]], clbits=creg[0])

    print(qc.draw(output="text"))


def _run_qft_demo(n_qubits: int, device_size: int | None) -> None:
    dev_size = device_size if device_size is not None else default_device_size(n_qubits)
    dist_qft = qft_circuit_dist(n_qubits=n_qubits, n_devices=2, device_size=dev_size)
    print(f"Registers: {[reg.name for reg in dist_qft.qregs]}")
    print(f"Circuit depth: {dist_qft.depth()}")
    print(dist_qft.draw(output="text", fold=120))


def _run_layout_demo(
    n_qubits: int,
    device_size: int | None,
    num_trials: int,
    seed: int,
    no_draw: bool,
) -> None:
    dev_size = device_size if device_size is not None else default_device_size(n_qubits)
    backend = FakeBrisbane()
    dist_qft = qft_circuit_dist(n_qubits, n_devices=2, device_size=dev_size)
    sliced = slice_brisbane_backend(dist_qft.num_qubits, monolithic=wrap_qiskit_backend(backend))

    print(describe_backend(sliced))
    if not no_draw:
        import matplotlib.pyplot as plt

        draw_backend_graph(sliced)
        plt.show()

    exp_ebits = expected_ebit_count(n_qubits, dev_size, "gate_packed")
    result, audit = map_dqft_circuit(
        dist_qft, sliced, expected_ebits=exp_ebits, num_trials=num_trials, seed=seed
    )
    print(f"Best transpiled depth: {result.depth} (over {result.iterations_run} trials)")
    print(f"Layout (virtual -> physical): {result.layout}")
    print(f"Audit: {audit}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="demo", required=True)

    subparsers.add_parser("ebit", help="Draw a cat-entangler / remote-CX / cat-disentangler circuit.")

    p_qft = subparsers.add_parser("qft", help="Build and draw a small distributed QFT circuit.")
    p_qft.add_argument("--n-qubits", type=int, default=4)
    p_qft.add_argument("--device-size", type=int, default=None)

    p_layout = subparsers.add_parser("layout", help="Run Q-DICE slicing and layout search on FakeBrisbane.")
    p_layout.add_argument("--n-qubits", type=int, default=4)
    p_layout.add_argument("--device-size", type=int, default=None)
    p_layout.add_argument("--num-trials", type=int, default=20)
    p_layout.add_argument("--seed", type=int, default=123456789)
    p_layout.add_argument("--no-draw", action="store_true")

    args = parser.parse_args()
    if args.demo == "ebit":
        _run_ebit_demo()
    elif args.demo == "qft":
        _run_qft_demo(args.n_qubits, args.device_size)
    elif args.demo == "layout":
        _run_layout_demo(args.n_qubits, args.device_size, args.num_trials, args.seed, args.no_draw)


if __name__ == "__main__":
    main()
