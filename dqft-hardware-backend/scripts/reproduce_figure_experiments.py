"""
Reproduce the Section VIII implementation experiments (Figures 15-19) from
Vernec, Silver, & Jacobsen, "Towards an Optimally Distributed Quantum Fourier
Transform Circuit" (arXiv:2606.18494v2), running all circuits on Qiskit's
noisy AerSimulator calibrated to the IBM Brisbane backend instead of real
IBM Quantum hardware.

Figures generated (Figure 20, IBM QPU wall-clock runtime, is skipped):
  - fig15_layout.png:                     Virtual 2-QPU layout on FakeBrisbane (n=4).
  - fig16_simulated_gate_packed_fidelity: Average fidelity vs. QFT size (gate-packed).
  - fig17_naive_vs_gate_packed_fidelity:  Average fidelity vs. QFT size (naive vs. gate-packed).
  - fig18_4qubit_input_fidelities:        Per-input fidelity & 1-sigma error bars (n=4, gate-packed).
  - fig19_middle_input_fidelity:          Single-input |2^(n-1)> fidelity & 1-sigma error bars.

Each method sweeps QFT size n = 1, 2, ... and stops as soon as its average
fidelity falls below `--stop-threshold` (default 1.0%), matching the paper.

Run from dqft-hardware-backend/ with:
    python scripts/reproduce_figure_experiments.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib

# Ensure headless figure generation works when --show is not passed.
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.visualization import plot_circuit_layout
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

# Allow running directly without requiring an editable install of `dqft`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dqft import (  # noqa: E402
    generate_compute_uncompute_circuits,
    qft_circuit_dist,
    qft_circuit_dist_naive,
)
from dqft.analysis import clean_counts  # noqa: E402
from dqft.layout import (  # noqa: E402
    build_disconnected_coupling_map,
    map_layout_to_circuit,
    run_random_layout_experiments,
)
from dqft.plotting import (  # noqa: E402
    plot_fidelity_method_comparison,
    plot_fidelity_vs_inputs,
    plot_fidelity_vs_size,
    plot_fidelity_vs_size_with_error,
)

# Virtual 2-QPU cut on IBM Brisbane (127-qubit Eagle r3):
# severing (58, 71), (62, 72), and (70, 74) leaves (66, 73) as the sole
# communication bridge between the top half (dev0) and bottom half (dev1).
_BRISBANE_DEV_A = {58, 62, 70}
_BRISBANE_DEV_B = {71, 72, 74}

_QFT_BUILDERS = {
    "gate_packed": qft_circuit_dist,
    "naive": qft_circuit_dist_naive,
}


def _binomial_std_percent(fidelity_pct: float, shots: int) -> float:
    """1-sigma standard deviation (in %) of a binomial proportion over `shots`."""
    p = fidelity_pct / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / shots) if shots > 0 else 0.0


def _build_transpiled_compute_uncompute_batch(
    n_qubits: int,
    tdist_qft: QuantumCircuit,
) -> list[QuantumCircuit]:
    """
    Build all 2**n_qubits transpiled compute-uncompute circuits directly from a
    single already-transpiled `tdist_qft` core.

    Because `benchmarks.py` places barriers around `qft_circuit_dist`, every
    input x in {0 .. 2**n - 1} shares the exact same routed/transpiled dQFT
    core and differs only by local single-qubit native gates on the data qubits:
      - Input prep on initial physical qubits: `x` for each 1-bit of x.
      - Analytic inverse QFT on final physical qubits:
          `rz(-angle); h` == `rz(-angle + pi/2); sx; rz(pi/2)` (Eagle r3 basis).
      - Final measurement into the `meas` classical register.
    """
    init_layout = tdist_qft.layout.initial_index_layout(filter_ancillas=True)
    final_layout = tdist_qft.layout.final_index_layout(filter_ancillas=True)
    # First n_qubits logical qubits are the data qubits (dev0, dev1, ...).
    phys_in = init_layout[:n_qubits]
    phys_out = final_layout[:n_qubits]

    num_phys = tdist_qft.num_qubits
    cl_comm_reg = tdist_qft.cregs[0]
    qft_ops = list(tdist_qft.data)

    # Pre-construct the shared middle+register template once.
    circuits: list[QuantumCircuit] = []
    for x in range(2 ** n_qubits):
        qc = QuantumCircuit(num_phys)
        qc.add_register(ClassicalRegister(len(cl_comm_reg), cl_comm_reg.name))
        meas_reg = ClassicalRegister(n_qubits, "meas")
        qc.add_register(meas_reg)

        # 1. Basis state preparation |x> on initial physical data qubits.
        for i in range(n_qubits):
            if (x >> (n_qubits - 1 - i)) & 1:
                qc.x(phys_in[i])
        qc.barrier(phys_in)

        # 2. Transpiled distributed QFT core (reuses the exact physical gates).
        qc.compose(tdist_qft, qubits=range(num_phys), clbits=[0], inplace=True)
        qc.barrier(phys_out)

        # 3. Analytic inverse QFT rotations in Eagle r3 native gates:
        #    H * Rz(-angle) == Rz(pi/2) * SX * Rz(pi/2 - angle) up to global phase.
        for i, j in zip(range(n_qubits), range(n_qubits - 1, -1, -1)):
            angle = math.pi * x / (2 ** j)
            q = phys_out[i]
            qc.rz(-angle + math.pi / 2.0, q)
            qc.sx(q)
            qc.rz(math.pi / 2.0, q)
        qc.barrier(phys_out)

        # 4. Measure data qubits into `meas`.
        for i in range(n_qubits):
            qc.measure(phys_out[i], meas_reg[i])

        circuits.append(qc)

    return circuits


def run_method_sweep(
    method: str,
    backend,
    simulator: AerSimulator,
    cloned_map,
    *,
    shots: int = 200,
    num_trials: int = 20,
    stop_threshold: float = 1.0,
    max_qubits: int = 12,
    seed: int = 123456789,
    capture_layout_n: int | None = 4,
):
    """
    Sweep QFT size n = 1, 2, ... for `method` ("gate_packed" or "naive")
    until average fidelity drops below `stop_threshold` (%) or `max_qubits`
    is reached.

    Returns:
        Tuple `(records, captured_transpiled_qft)` where `records` maps
        str(n) -> metrics dict and `captured_transpiled_qft` is the transpiled
        dQFT circuit for `capture_layout_n` (for Figure 15), or None.
    """
    builder = _QFT_BUILDERS[method]
    records: dict[str, dict] = {}
    captured_circuit = None

    print(f"\n=== Running simulated sweep: {method} (shots={shots}, stop<{stop_threshold}%) ===", flush=True)
    for n in range(1, max_qubits + 1):
        t0 = time.perf_counter()
        device_size = (n + 1) // 2

        dist_qft = builder(n, n_devices=2, device_size=device_size)
        layout_depths, best_layout = run_random_layout_experiments(
            dist_qft, backend, cloned_map, num_trials=num_trials, seed=seed
        )
        best_depth = min(layout_depths.values())

        pm_core = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            coupling_map=cloned_map,
            initial_layout=best_layout,
            seed_transpiler=seed,
        )
        tdist_qft = pm_core.run(dist_qft)

        if capture_layout_n is not None and n == capture_layout_n:
            captured_circuit = tdist_qft

        if n == 1:
            bench_circuits = generate_compute_uncompute_circuits(
                n, n_devices=2, device_size=device_size, method=method
            )
            initial_layout_list = map_layout_to_circuit(best_layout, dist_qft, bench_circuits[0])
            pm_final = generate_preset_pass_manager(
                optimization_level=3,
                backend=backend,
                coupling_map=cloned_map,
                initial_layout=initial_layout_list,
                seed_transpiler=seed,
            )
            transpiled_circuits = [pm_final.run(qc) for qc in bench_circuits]
        else:
            transpiled_circuits = _build_transpiled_compute_uncompute_batch(n, tdist_qft)

        # Run in parallel batches across available CPU cores.
        chunk_size = 128
        per_input_fidelities: list[float] = []
        per_input_stds: list[float] = []
        ideal_key = "0" * n

        for start in range(0, len(transpiled_circuits), chunk_size):
            batch = transpiled_circuits[start : start + chunk_size]
            job_result = simulator.run(
                batch, shots=shots, seed_simulator=seed + n * 1000 + start
            ).result()
            for idx in range(len(batch)):
                cleaned = clean_counts(job_result.get_counts(idx))
                total = sum(cleaned.values())
                fid = (cleaned.get(ideal_key, 0) / total) * 100.0 if total else 0.0
                per_input_fidelities.append(round(fid, 4))
                per_input_stds.append(round(_binomial_std_percent(fid, total), 4))

        avg_fidelity = sum(per_input_fidelities) / len(per_input_fidelities)
        middle_idx = 2 ** (n - 1)
        mid_fid = per_input_fidelities[middle_idx]
        mid_std = per_input_stds[middle_idx]
        elapsed = time.perf_counter() - t0

        records[str(n)] = {
            "n_qubits": n,
            "device_size": device_size,
            "num_circuits": len(transpiled_circuits),
            "shots_per_circuit": shots,
            "best_dist_qft_depth": best_depth,
            "avg_fidelity_pct": round(avg_fidelity, 4),
            "middle_input": middle_idx,
            "middle_input_fidelity_pct": mid_fid,
            "middle_input_std_pct": mid_std,
            "per_input_fidelities_pct": per_input_fidelities,
            "per_input_stds_pct": per_input_stds,
            "sim_wall_time_s": round(elapsed, 2),
        }

        print(
            f"  n={n:2d} (2^n={len(transpiled_circuits):4d} circuits): "
            f"best_depth={best_depth:4d}, avg_fid={avg_fidelity:6.2f}%, "
            f"mid(|{middle_idx}>)={mid_fid:6.2f}% ± {mid_std:4.2f}%, "
            f"elapsed={elapsed:6.2f}s",
            flush=True,
        )

        if avg_fidelity < stop_threshold:
            print(
                f"  -> Average fidelity dropped below {stop_threshold}% at n={n}; stopping {method}.",
                flush=True,
            )
            break

    return records, captured_circuit


def generate_figures(
    results_data: dict,
    output_dir: Path,
    *,
    captured_layout_circuit=None,
    backend=None,
    show: bool = False,
):
    """Generate Figures 15 (if circuit provided) and 16-19 from `results_data`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gp = results_data.get("gate_packed", {})
    naive = results_data.get("naive", {})

    # Figure 15: Virtual partition layout diagram (n=4 gate-packed dQFT)
    if captured_layout_circuit is not None and backend is not None:
        fig15 = plot_circuit_layout(captured_layout_circuit, backend, view="physical")
        fig15_path = output_dir / "fig15_layout.png"
        fig15.savefig(fig15_path, dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig15)
        print(f"Saved {fig15_path}")

    # Figure 16: Simulated average fidelity of gate-packed dQFT
    if gp:
        gp_fids = {int(k): v["avg_fidelity_pct"] for k, v in gp.items()}
        fig16_path = output_dir / "fig16_simulated_gate_packed_fidelity.png"
        plot_fidelity_vs_size(
            gp_fids,
            title="Distributed QFT Fidelities (Simulated FakeBrisbane)",
            save_path=fig16_path,
            show=show,
        )
        print(f"Saved {fig16_path}")

    # Figure 17: Average fidelity comparison — Naive vs. Gate Packing
    if gp and naive:
        sizes_naive = sorted(int(k) for k in naive)
        sizes_gp = sorted(int(k) for k in gp)
        fig17_path = output_dir / "fig17_naive_vs_gate_packed_fidelity.png"
        plot_fidelity_method_comparison(
            sizes_naive=sizes_naive,
            naive_fidelity=[naive[str(s)]["avg_fidelity_pct"] for s in sizes_naive],
            gate_packing_fidelity=[gp[str(s)]["avg_fidelity_pct"] for s in sizes_gp],
            sizes_gate_packing=sizes_gp,
            title="Fidelity vs. QFT Size (Simulated FakeBrisbane)",
            save_path=fig17_path,
            show=show,
        )
        print(f"Saved {fig17_path}")

    # Figure 18: Per-input fidelity variance for 4-qubit gate-packed dQFT
    if "4" in gp:
        rec4 = gp["4"]
        inputs = list(range(len(rec4["per_input_fidelities_pct"])))
        fig18_path = output_dir / "fig18_4qubit_input_fidelities.png"
        plot_fidelity_vs_inputs(
            inputs=inputs,
            fidelities=rec4["per_input_fidelities_pct"],
            yerr=rec4["per_input_stds_pct"],
            title="Fidelity vs. QFT Inputs (4-Qubit Gate-Packed, Simulated)",
            ylim=None,
            save_path=fig18_path,
            show=show,
        )
        print(f"Saved {fig18_path}")

    # Figure 19: Output fidelity for middle input |2^(n-1)> vs. QFT size (gate-packed)
    if gp:
        stop_threshold = results_data.get("config", {}).get("stop_threshold", 1.0)
        gp_sizes_sorted = sorted(int(k) for k in gp)
        fig19_sizes, fig19_fids, fig19_errs = [], [], []
        for s in gp_sizes_sorted:
            rec = gp[str(s)]
            fig19_sizes.append(s)
            fig19_fids.append(rec["middle_input_fidelity_pct"])
            fig19_errs.append(rec["middle_input_std_pct"])
            if rec["middle_input_fidelity_pct"] < stop_threshold:
                break

        fig19_path = output_dir / "fig19_middle_input_fidelity.png"
        plot_fidelity_vs_size_with_error(
            sizes=fig19_sizes,
            fidelities=fig19_fids,
            yerr=fig19_errs,
            title="Fidelity vs. QFT Size (Input $|2^{n-1}\\rangle$, Simulated)",
            save_path=fig19_path,
            show=show,
        )
        print(f"Saved {fig19_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shots", type=int, default=200,
        help="Measurement shots per computational-basis input circuit (default: 200).",
    )
    parser.add_argument(
        "--num-trials", type=int, default=20,
        help="Random constrained layout trials per (method, n) (default: 20).",
    )
    parser.add_argument(
        "--stop-threshold", type=float, default=1.0,
        help="Stop sweeping a method once average fidelity drops below this %% (default: 1.0).",
    )
    parser.add_argument(
        "--max-qubits", type=int, default=12,
        help="Upper safety limit on QFT data qubits (default: 12).",
    )
    parser.add_argument(
        "--seed", type=int, default=123456789,
        help="Base RNG seed for layout search, transpiler, and AerSimulator.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=_REPO_ROOT / "results" / "simulated_figures",
        help="Directory to write JSON results and PNG figures.",
    )
    parser.add_argument(
        "--plot-only", type=Path, default=None,
        help="Skip simulation and re-plot figures from an existing simulated_results.json.",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display figures interactively in addition to saving PNG files.",
    )
    args = parser.parse_args()

    if args.plot_only is not None:
        with open(args.plot_only) as f:
            results_data = json.load(f)
        generate_figures(results_data, args.output_dir, show=args.show)
        return

    backend = FakeBrisbane()
    n_threads = os.cpu_count() or 4
    simulator = AerSimulator.from_backend(backend, method="statevector")
    simulator.set_options(
        max_parallel_threads=n_threads,
        max_parallel_experiments=n_threads,
        max_parallel_shots=1,
    )
    cloned_map = build_disconnected_coupling_map(backend, _BRISBANE_DEV_A, _BRISBANE_DEV_B)

    gp_records, captured_circuit = run_method_sweep(
        "gate_packed",
        backend,
        simulator,
        cloned_map,
        shots=args.shots,
        num_trials=args.num_trials,
        stop_threshold=args.stop_threshold,
        max_qubits=args.max_qubits,
        seed=args.seed,
        capture_layout_n=4,
    )

    naive_records, _ = run_method_sweep(
        "naive",
        backend,
        simulator,
        cloned_map,
        shots=args.shots,
        num_trials=args.num_trials,
        stop_threshold=args.stop_threshold,
        max_qubits=args.max_qubits,
        seed=args.seed,
        capture_layout_n=None,
    )

    results_data = {
        "config": {
            "backend": backend.name,
            "shots": args.shots,
            "num_trials": args.num_trials,
            "stop_threshold": args.stop_threshold,
            "max_qubits": args.max_qubits,
            "seed": args.seed,
        },
        "gate_packed": gp_records,
        "naive": naive_records,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "simulated_results.json"
    with open(json_path, "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"\nSaved numerical results to {json_path}")

    generate_figures(
        results_data,
        args.output_dir,
        captured_layout_circuit=captured_circuit,
        backend=backend,
        show=args.show,
    )


if __name__ == "__main__":
    main()
