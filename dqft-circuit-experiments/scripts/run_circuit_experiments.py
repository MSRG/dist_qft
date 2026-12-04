"""
Run distributed QFT circuit experiments (Figures 15-19) from
Vernec, Silver, & Jacobsen, "Towards an Optimally Distributed Quantum Fourier
Transform Circuit" (arXiv:2606.18494v2) using the Q-DICE framework
(Silver, Vernec, & Jacobsen, arXiv:2606.11340), supporting both simulated and
hardware-targeted backends.

Uses Q-DICE for:
  1. QPU slicing (`qdice.slice_qpu`) of 127-qubit IBM FakeBrisbane into virtual
     QPUs (`dev0`, `dev1`) linked solely by `(66, 73)`.
  2. Boundary-aware circuit mapping (`qdice.distributed_aware_mapping`) with
     pinned communication ports `(66, 73)`.
  3. Nonlocal interconnect noise (`qdice.noise_models` + `qdice.reference_parameters`)
     injected on `(66, 73)` on top of FakeBrisbane's calibrated intra-QPU noise.

Run from dqft-circuit-experiments/ with:
    python scripts/run_circuit_experiments.py
    python scripts/run_circuit_experiments.py --regimes Chou_et_al Main_et_al
    python scripts/run_circuit_experiments.py --link-regime none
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

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.visualization import plot_circuit_layout
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdice.reference_parameters import REFERENCE_NOISE_PARAMETERS  # noqa: E402

from dqft import (  # noqa: E402
    generate_compute_uncompute_circuits,
    qft_circuit_dist,
    qft_circuit_dist_naive,
)
from dqft.analysis import clean_counts  # noqa: E402
from dqft.plotting import (  # noqa: E402
    plot_fidelity_method_comparison,
    plot_fidelity_vs_inputs,
    plot_fidelity_vs_size,
    plot_fidelity_vs_size_with_error,
)
from dqft.qdice_adapter import (  # noqa: E402
    build_brisbane_base_noise_model,
    build_qdice_noise_model,
    expected_ebit_count,
    map_dqft_circuit,
    slice_brisbane_backend,
    wrap_qiskit_backend,
)

_QFT_BUILDERS = {
    "gate_packed": qft_circuit_dist,
    "naive": qft_circuit_dist_naive,
}

_REGIME_LABELS = {
    "Chou_et_al": "Q-DICE Hamiltonian (Chou et al.)",
    "Yan_et_al": "Q-DICE Hamiltonian (Yan et al.)",
    "IBM_Marrakesh_Calibration": "Q-DICE Hamiltonian (IBM Marrakesh)",
    "Main_et_al": "Q-DICE Entanglement (Main et al., p=0.14)",
    "Tsujimoto_et_al": "Q-DICE Entanglement (Tsujimoto et al., p=0.16)",
    "Pompili_et_al": "Q-DICE Entanglement (Pompili et al., p=0.20)",
    "Iuliano_et_al": "Q-DICE Entanglement (Iuliano et al., p=0.235)",
    "none": "Q-DICE Sliced FakeBrisbane (On-Chip Link)",
}


def _binomial_std_percent(fidelity_pct: float, shots: int) -> float:
    p = fidelity_pct / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / shots) if shots > 0 else 0.0


def build_transpiled_compute_uncompute_batch(
    n_qubits: int,
    tdist_qft: QuantumCircuit,
) -> list[QuantumCircuit]:
    """Build all 2**n_qubits Eagle-native compute-uncompute circuits from one mapped core."""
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
                qc.x(phys_in[i])
        qc.barrier(phys_in)

        qc.compose(tdist_qft, qubits=range(num_phys), clbits=[0], inplace=True)
        qc.barrier(phys_out)

        for i, j in zip(range(n_qubits), range(n_qubits - 1, -1, -1)):
            angle = math.pi * x / (2 ** j)
            q = phys_out[i]
            qc.rz(-angle + math.pi / 2.0, q)
            qc.sx(q)
            qc.rz(math.pi / 2.0, q)
        qc.barrier(phys_out)

        for i in range(n_qubits):
            qc.measure(phys_out[i], meas_reg[i])
        circuits.append(qc)
    return circuits


def run_circuit_method_sweep(
    method: str,
    monolithic_qpu,
    simulator: AerSimulator,
    *,
    regime_label: str,
    shots: int = 200,
    num_trials: int = 20,
    stop_threshold: float = 1.0,
    max_qubits: int = 12,
    seed: int = 123456789,
    capture_layout_n: int | None = 4,
):
    builder = _QFT_BUILDERS[method]
    records: dict[str, dict] = {}
    captured_circuit = None

    print(f"\n=== Running circuit experiment sweep [{regime_label}]: {method} (shots={shots}, stop<{stop_threshold}%) ===", flush=True)
    for n in range(1, max_qubits + 1):
        t0 = time.perf_counter()
        device_size = (n + 1) // 2
        exp_ebits = expected_ebit_count(n, device_size, method)

        if n == 1:
            bench = generate_compute_uncompute_circuits(n, 2, device_size, method=method)
            sliced = slice_brisbane_backend(bench[0].num_qubits, monolithic=monolithic_qpu)
            core_map, audit = map_dqft_circuit(
                builder(n, 2, device_size), sliced, expected_ebits=0, num_trials=num_trials, seed=seed
            )
            best_depth, qdice_layout = core_map.depth, {str(k): v for k, v in core_map.layout.items()}
            transpiled = [
                map_dqft_circuit(qc, sliced, expected_ebits=0, num_trials=1, seed=seed + idx)[0].circuit
                for idx, qc in enumerate(bench)
            ]
        else:
            dist_qft = builder(n, 2, device_size)
            sliced = slice_brisbane_backend(dist_qft.num_qubits, monolithic=monolithic_qpu)
            mapped, audit = map_dqft_circuit(
                dist_qft, sliced, expected_ebits=exp_ebits, num_trials=num_trials, seed=seed
            )
            best_depth, qdice_layout = mapped.depth, {str(k): v for k, v in mapped.layout.items()}
            if capture_layout_n is not None and n == capture_layout_n:
                captured_circuit = mapped.circuit
            transpiled = build_transpiled_compute_uncompute_batch(n, mapped.circuit)

        per_input_fids: list[float] = []
        per_input_stds: list[float] = []
        ideal_key = "0" * n

        for start in range(0, len(transpiled), 128):
            batch = transpiled[start : start + 128]
            res = simulator.run(batch, shots=shots, seed_simulator=seed + n * 1000 + start).result()
            for idx in range(len(batch)):
                cleaned = clean_counts(res.get_counts(idx))
                total = sum(cleaned.values())
                fid = (cleaned.get(ideal_key, 0) / total) * 100.0 if total else 0.0
                per_input_fids.append(round(fid, 4))
                per_input_stds.append(round(_binomial_std_percent(fid, total), 4))

        avg_fid = sum(per_input_fids) / len(per_input_fids)
        mid_idx = 2 ** (n - 1)
        elapsed = time.perf_counter() - t0

        records[str(n)] = {
            "n_qubits": n,
            "device_size": device_size,
            "num_circuits": len(transpiled),
            "shots_per_circuit": shots,
            "expected_ebits": exp_ebits,
            "nonlocal_2q_gates": audit["nonlocal_2q_gates"],
            "local_2q_gates": audit["local_2q_gates"],
            "illegal_cross_boundary_gates": audit["illegal_cross_boundary_gates"],
            "rejected_bridge_swap_trials": audit["rejected_bridge_swap_trials"],
            "best_dist_qft_depth": best_depth,
            "qdice_layout": qdice_layout,
            "avg_fidelity_pct": round(avg_fid, 4),
            "middle_input": mid_idx,
            "middle_input_fidelity_pct": per_input_fids[mid_idx],
            "middle_input_std_pct": per_input_stds[mid_idx],
            "per_input_fidelities_pct": per_input_fids,
            "per_input_stds_pct": per_input_stds,
            "sim_wall_time_s": round(elapsed, 2),
        }

        print(
            f"  n={n:2d} (2^n={len(transpiled):4d}): depth={best_depth:4d}, "
            f"ebits={audit['nonlocal_2q_gates']:2d}/{exp_ebits:2d}, "
            f"avg_fid={avg_fid:6.2f}%, mid(|{mid_idx}>)={per_input_fids[mid_idx]:6.2f}% "
            f"± {per_input_stds[mid_idx]:4.2f}%, elapsed={elapsed:6.2f}s",
            flush=True,
        )
        if avg_fid < stop_threshold:
            print(f"  -> Below {stop_threshold}% at n={n}; stopping {method}.", flush=True)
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
    """Generate Figures 15 (if circuit provided) and 16-19 from Q-DICE results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gp = results_data.get("gate_packed", {})
    naive = results_data.get("naive", {})
    regime = results_data.get("config", {}).get("link_regime", "Chou_et_al")
    label = _REGIME_LABELS.get(regime, f"Q-DICE ({regime})")

    if captured_layout_circuit is not None and backend is not None:
        fig15 = plot_circuit_layout(captured_layout_circuit, backend, view="physical")
        fig15.savefig(output_dir / "fig15_layout.png", dpi=200, bbox_inches="tight")
        plt.show() if show else plt.close(fig15)

    if gp:
        plot_fidelity_vs_size(
            {int(k): v["avg_fidelity_pct"] for k, v in gp.items()},
            title=f"Distributed QFT Fidelities\n({label})",
            save_path=output_dir / "fig16_gate_packed_fidelity.png",
            show=show,
        )

    if gp and naive:
        s_nv, s_gp = sorted(int(k) for k in naive), sorted(int(k) for k in gp)
        plot_fidelity_method_comparison(
            sizes_naive=s_nv,
            naive_fidelity=[naive[str(s)]["avg_fidelity_pct"] for s in s_nv],
            gate_packing_fidelity=[gp[str(s)]["avg_fidelity_pct"] for s in s_gp],
            sizes_gate_packing=s_gp,
            title=f"Fidelity vs. QFT Size\n({label})",
            save_path=output_dir / "fig17_naive_vs_gate_packed_fidelity.png",
            show=show,
        )

    if "4" in gp:
        rec4 = gp["4"]
        plot_fidelity_vs_inputs(
            inputs=list(range(len(rec4["per_input_fidelities_pct"]))),
            fidelities=rec4["per_input_fidelities_pct"],
            yerr=rec4["per_input_stds_pct"],
            title=f"Fidelity vs. QFT Inputs (4-Qubit Gate-Packed)\n({label})",
            save_path=output_dir / "fig18_4qubit_input_fidelities.png",
            show=show,
        )

    if gp:
        thresh = results_data.get("config", {}).get("stop_threshold", 1.0)
        sizes, fids, errs = [], [], []
        for s in sorted(int(k) for k in gp):
            rec = gp[str(s)]
            sizes.append(s)
            fids.append(rec["middle_input_fidelity_pct"])
            errs.append(rec["middle_input_std_pct"])
            if rec["middle_input_fidelity_pct"] < thresh:
                break
        plot_fidelity_vs_size_with_error(
            sizes=sizes,
            fidelities=fids,
            yerr=errs,
            title=f"Fidelity vs. QFT Size (Input $|2^{{n-1}}\\rangle$)\n({label})",
            save_path=output_dir / "fig19_middle_input_fidelity.png",
            show=show,
        )


def generate_regime_comparison_figure(
    regime_results: dict[str, dict],
    output_path: Path,
    *,
    show: bool = False,
):
    """Compare Gate-Packed vs. Naive fidelity and gate-packing gain across Q-DICE regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    all_sizes: set[int] = set()
    all_deltas: list[float] = []
    for idx, (key, data) in enumerate(regime_results.items()):
        label = _REGIME_LABELS.get(key, f"Q-DICE ({key})")
        color = palette[idx % len(palette)]
        gp, nv = data.get("gate_packed", {}), data.get("naive", {})
        s_gp, s_nv = sorted(int(k) for k in gp), sorted(int(k) for k in nv)
        all_sizes.update(s_gp)
        all_sizes.update(s_nv)

        ax1.plot(s_gp, [gp[str(s)]["avg_fidelity_pct"] for s in s_gp], "s-", color=color, lw=2.0, label=f"{label} — Gate-Packed")
        ax1.plot(s_nv, [nv[str(s)]["avg_fidelity_pct"] for s in s_nv], "o--", color=color, lw=1.5, alpha=0.8, label=f"{label} — Naive")

        common = sorted(set(s_gp) & set(s_nv))
        deltas = [gp[str(s)]["avg_fidelity_pct"] - nv[str(s)]["avg_fidelity_pct"] for s in common]
        all_deltas.extend(deltas)
        ax2.plot(common, deltas, "o-", color=color, lw=2.0, label=label)

    xticks = sorted(all_sizes)
    ax1.set_xticks(xticks)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Number of Qubits ($n$)")
    ax1.set_ylabel("Average Fidelity (%)")
    ax1.set_title("dQFT Average Fidelity: Gate-Packed vs. Naive")
    ax1.grid(True, alpha=0.4)
    ax1.legend(fontsize=8, loc="upper right")

    ax2.axhline(0.0, color="black", lw=0.8, ls=":")
    ax2.set_xticks(xticks)
    ax2.set_ylim(-0.3, max((max(all_deltas) if all_deltas else 5.0) * 1.35, 1.0))
    ax2.set_xlabel("Number of Qubits ($n$)")
    ax2.set_ylabel("Gate-Packing Gain $F_{\\mathrm{GP}} - F_{\\mathrm{Naive}}$ (pp)")
    ax2.set_title("Fidelity Advantage of Gate Packing Across Q-DICE Link Regimes")
    ax2.grid(True, alpha=0.4)
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("Distributed QFT Circuit Experiments Across Link Regimes", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show() if show else plt.close(fig)


def main():
    valid_regimes = sorted(REFERENCE_NOISE_PARAMETERS.keys()) + ["none"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link-regime", choices=valid_regimes, default="Chou_et_al")
    parser.add_argument("--regimes", nargs="+", choices=valid_regimes, default=None)
    parser.add_argument("--link-only", action="store_true", help="Omit local FakeBrisbane noise.")
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument("--num-trials", type=int, default=20)
    parser.add_argument("--stop-threshold", type=float, default=1.0)
    parser.add_argument("--max-qubits", type=int, default=12)
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "results" / "circuit_experiments")
    parser.add_argument("--plot-only", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.plot_only is not None:
        with open(args.plot_only) as f:
            generate_figures(json.load(f), args.output_dir, show=args.show)
        return

    backend = FakeBrisbane()
    monolithic_qpu = wrap_qiskit_backend(backend)
    base_nm = None if args.link_only else build_brisbane_base_noise_model(backend)
    n_threads = os.cpu_count() or 4

    regimes = args.regimes or [args.link_regime]
    all_results: dict[str, dict] = {}

    for regime in regimes:
        nm, link_meta = build_qdice_noise_model(
            None if regime == "none" else regime,
            backend=backend,
            base_noise_model=base_nm,
            include_local_noise=not args.link_only,
        )
        sim = AerSimulator(method="statevector", noise_model=nm)
        sim.set_options(max_parallel_threads=n_threads, max_parallel_experiments=n_threads, max_parallel_shots=1)

        label = _REGIME_LABELS.get(regime, regime)
        gp_rec, captured = run_circuit_method_sweep(
            "gate_packed", monolithic_qpu, sim, regime_label=label,
            shots=args.shots, num_trials=args.num_trials, stop_threshold=args.stop_threshold,
            max_qubits=args.max_qubits, seed=args.seed, capture_layout_n=4,
        )
        nv_rec, _ = run_circuit_method_sweep(
            "naive", monolithic_qpu, sim, regime_label=label,
            shots=args.shots, num_trials=args.num_trials, stop_threshold=args.stop_threshold,
            max_qubits=args.max_qubits, seed=args.seed, capture_layout_n=None,
        )

        data = {
            "config": {
                "emulator": "Q-DICE (qdice-emulator 0.1.0)",
                "base_backend": backend.name,
                "link_regime": regime,
                "link_metadata": link_meta,
                "shots": args.shots,
                "num_trials": args.num_trials,
                "stop_threshold": args.stop_threshold,
                "max_qubits": args.max_qubits,
                "seed": args.seed,
            },
            "gate_packed": gp_rec,
            "naive": nv_rec,
        }
        target_dir = args.output_dir / regime.lower() if len(regimes) > 1 else args.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        with open(target_dir / "circuit_experiment_results.json", "w") as f:
            json.dump(data, f, indent=2)
        generate_figures(data, target_dir, captured_layout_circuit=captured, backend=backend, show=args.show)
        all_results[regime] = data

    if len(regimes) > 1:
        generate_regime_comparison_figure(
            all_results, args.output_dir / "fig_regime_comparison.png", show=args.show
        )


if __name__ == "__main__":
    main()
