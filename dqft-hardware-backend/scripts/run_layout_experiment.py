"""
Demonstrate Q-DICE slicing and boundary-aware layout search on IBM FakeBrisbane.

Run with:
    python scripts/run_layout_experiment.py
    python scripts/run_layout_experiment.py --n-qubits 4 --num-trials 20 --no-draw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qiskit_ibm_runtime.fake_provider import FakeBrisbane

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdice.utils import describe_backend, draw_backend_graph  # noqa: E402

from dqft import qft_circuit_dist  # noqa: E402
from dqft.qdice_adapter import (  # noqa: E402
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    wrap_qiskit_backend,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-qubits", type=int, default=4, help="Logical qubits in the distributed QFT.")
    parser.add_argument("--device-size", type=int, default=2, help="Data qubits per virtual QPU.")
    parser.add_argument("--num-trials", type=int, default=20, help="Q-DICE mapping iterations.")
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--no-draw", action="store_true", help="Skip drawing the sliced backend graph.")
    args = parser.parse_args()

    backend = FakeBrisbane()
    dist_qft = qft_circuit_dist(args.n_qubits, n_devices=2, device_size=args.device_size)
    sliced = slice_brisbane_backend(dist_qft.num_qubits, monolithic=wrap_qiskit_backend(backend))

    print(describe_backend(sliced))
    if not args.no_draw:
        import matplotlib.pyplot as plt

        draw_backend_graph(sliced)
        plt.show()

    exp_ebits = expected_ebit_count(args.n_qubits, args.device_size, "gate_packed")
    result, audit = map_dqft_circuit(
        dist_qft, sliced, expected_ebits=exp_ebits, num_trials=args.num_trials, seed=args.seed
    )
    print(f"Best transpiled depth: {result.depth} (over {result.iterations_run} trials)")
    print(f"Layout (virtual -> physical): {result.layout}")
    print(f"Audit: {audit}")


if __name__ == "__main__":
    main()
