"""
Run distributed QFT circuit experiments (Figures 15-19) from
Vernec, Silver, & Jacobsen, "Towards an Optimally Distributed Quantum Fourier
Transform Circuit" (arXiv:2606.18494v2) using the Q-DICE framework
(Silver, Vernec, & Jacobsen, arXiv:2606.11340).

Default backend: 2x IonQ Forte Enterprise 1 (`ionq.qpu.forte-enterprise-1`)
stitched via `qdice.stitch_qpus()` across photonic link `(0, 36)` with
entanglement-mediated link noise (`Main_et_al`). IBM FakeBrisbane
(`--backend fake_brisbane`, sliced via `qdice.slice_qpu()`) is optional.

Run from dqft-circuit-experiments/ with:
    uv run python scripts/run_circuit_experiments.py
    uv run python scripts/run_circuit_experiments.py --regimes Main_et_al Pompili_et_al
    uv run python scripts/run_circuit_experiments.py --backend fake_brisbane --regimes Chou_et_al Main_et_al
    uv run python scripts/run_circuit_experiments.py --link-regime none
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

from qdice.reference_parameters import REFERENCE_NOISE_PARAMETERS, list_references
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from dqft import (
    DIST_QFT_BUILDERS,
    build_transpiled_compute_uncompute_batch,
    default_device_size,
)
from dqft.analysis import clean_counts
from dqft.plotting import (
    REGIME_LABELS,
    generate_figures,
    generate_regime_comparison_figure,
)
from dqft.qdice_adapter import (
    IONQ_FORTE_ENTERPRISE_SPECS,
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

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENTANGLEMENT_REGIMES = sorted(list_references("Entanglement-Mediated").keys())


def _binomial_std_percent(fidelity_pct: float, shots: int) -> float:
    p = fidelity_pct / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / shots) if shots > 0 else 0.0


def run_circuit_method_sweep(
    method: str,
    *,
    backend_kind: str,
    distributed_qpu_factory,
    basis_gates: tuple[str, ...],
    simulator: AerSimulator,
    regime_label: str,
    shots: int = 200,
    num_trials: int = 5,
    stop_threshold: float = 1.0,
    max_qubits: int = 12,
    seed: int = 123456789,
    capture_layout_n: int | None = 4,
):
    builder = DIST_QFT_BUILDERS[method]
    records: dict[str, dict] = {}
    captured_circuit = None
    captured_layout = None
    captured_qpu = None

    print(
        f"\n=== Running circuit experiment sweep [{backend_kind} | {regime_label}]: "
        f"{method} (shots={shots}, stop<{stop_threshold}%) ===",
        flush=True,
    )
    for n in range(2, max_qubits + 1):
        t0 = time.perf_counter()
        device_size = default_device_size(n)
        exp_ebits = expected_ebit_count(n, device_size, method)

        dist_qft = builder(n, 2, device_size)
        dist_qpu = distributed_qpu_factory(dist_qft.num_qubits)
        mapped, audit = map_dqft_circuit(
            dist_qft, dist_qpu, expected_ebits=exp_ebits, num_trials=num_trials, seed=seed
        )
        best_depth = mapped.depth
        qdice_layout = {str(k): v for k, v in mapped.layout.items()}
        if capture_layout_n is not None and n == capture_layout_n:
            captured_circuit = mapped.circuit
            captured_layout = dict(mapped.layout)
            captured_qpu = dist_qpu

        transpiled = build_transpiled_compute_uncompute_batch(
            n, mapped.circuit, basis_gates=basis_gates
        )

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
            f"local_2q={audit['local_2q_gates']:3d}, "
            f"avg_fid={avg_fid:6.2f}%, mid(|{mid_idx}>)={per_input_fids[mid_idx]:6.2f}% "
            f"± {per_input_stds[mid_idx]:4.2f}%, elapsed={elapsed:6.2f}s",
            flush=True,
        )
        if avg_fid < stop_threshold:
            print(f"  -> Below {stop_threshold}% at n={n}; stopping {method}.", flush=True)
            break

    return records, (captured_circuit, captured_layout, captured_qpu)


def main():
    valid_regimes = sorted(REFERENCE_NOISE_PARAMETERS.keys()) + ["none"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["ionq_forte_enterprise", "fake_brisbane"],
        default="ionq_forte_enterprise",
        help=(
            "Distributed QPU backend architecture. Default: 'ionq_forte_enterprise' "
            "(2x IonQ Forte Enterprise 1 stitched via an entanglement-mediated photonic link)."
        ),
    )
    parser.add_argument(
        "--link-regime",
        choices=valid_regimes,
        default=None,
        help=(
            "Q-DICE reference link noise regime. Defaults to 'Main_et_al' "
            "(entanglement-mediated, p=0.14) for IonQ Forte Enterprise 1, or "
            "'Chou_et_al' for FakeBrisbane."
        ),
    )
    parser.add_argument("--regimes", nargs="+", choices=valid_regimes, default=None)
    parser.add_argument("--link-only", action="store_true", help="Omit intra-QPU local noise.")
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument(
        "--num-trials",
        type=int,
        default=None,
        help="Layout trials per (method, n). Defaults to 5 for IonQ and 20 for FakeBrisbane.",
    )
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

    default_regime = "Main_et_al" if args.backend == "ionq_forte_enterprise" else "Chou_et_al"
    regimes = args.regimes if args.regimes is not None else [args.link_regime or default_regime]

    if args.backend == "ionq_forte_enterprise":
        allowed_ionq = set(_ENTANGLEMENT_REGIMES) | {"none"}
        invalid = [r for r in regimes if r not in allowed_ionq]
        if invalid:
            parser.error(
                f"Backend 'ionq_forte_enterprise' uses entanglement-mediated links; "
                f"invalid regime(s): {invalid}. Choose from {sorted(allowed_ionq)}."
            )

    num_trials = (
        args.num_trials
        if args.num_trials is not None
        else (5 if args.backend == "ionq_forte_enterprise" else 20)
    )

    ibm_backend = None
    if args.backend == "ionq_forte_enterprise":
        ionq_distributed_qpu = stitch_ionq_backend(n_devices=2, specs=IONQ_FORTE_ENTERPRISE_SPECS)
        base_nm = None if args.link_only else build_ionq_base_noise_model(IONQ_FORTE_ENTERPRISE_SPECS)
        basis_gates = IONQ_FORTE_ENTERPRISE_SPECS.basis_gates
        base_backend_id = IONQ_FORTE_ENTERPRISE_SPECS.backend_name
        architecture_desc = "2x 36-qubit IonQ Forte Enterprise 1 (stitched via photonic link)"
        qpu_factory = lambda _n_q: ionq_distributed_qpu
    else:
        ibm_backend = FakeBrisbane()
        monolithic_qpu = wrap_qiskit_backend(ibm_backend)
        base_nm = None if args.link_only else build_brisbane_base_noise_model(ibm_backend)
        basis_gates = tuple(ibm_backend.configuration().basis_gates)
        base_backend_id = ibm_backend.name
        architecture_desc = "127-qubit IBM FakeBrisbane (sliced virtual 2-QPU)"
        qpu_factory = lambda n_q: slice_brisbane_backend(n_q, monolithic=monolithic_qpu)

    qdice_version = importlib.metadata.version("qdice-emulator")
    n_threads = os.cpu_count() or 4
    all_results: dict[str, dict] = {}

    for regime in regimes:
        link_ref = None if regime == "none" else regime
        if args.backend == "ionq_forte_enterprise":
            nm, link_meta = build_ionq_qdice_noise_model(
                link_reference=link_ref,
                specs=IONQ_FORTE_ENTERPRISE_SPECS,
                base_noise_model=base_nm,
                include_local_noise=not args.link_only,
                require_entanglement_mediated=True,
            )
        else:
            nm, link_meta = build_qdice_noise_model(
                link_reference=link_ref,
                backend=ibm_backend,
                base_noise_model=base_nm,
                include_local_noise=not args.link_only,
            )

        sim = AerSimulator(method="statevector", noise_model=nm)
        sim.set_options(max_parallel_threads=n_threads, max_parallel_experiments=n_threads, max_parallel_shots=1)

        label = REGIME_LABELS.get(regime, regime)
        gp_rec, captured_info = run_circuit_method_sweep(
            "gate_packed",
            backend_kind=args.backend,
            distributed_qpu_factory=qpu_factory,
            basis_gates=basis_gates,
            simulator=sim,
            regime_label=label,
            shots=args.shots,
            num_trials=num_trials,
            stop_threshold=args.stop_threshold,
            max_qubits=args.max_qubits,
            seed=args.seed,
            capture_layout_n=4,
        )
        nv_rec, _ = run_circuit_method_sweep(
            "naive",
            backend_kind=args.backend,
            distributed_qpu_factory=qpu_factory,
            basis_gates=basis_gates,
            simulator=sim,
            regime_label=label,
            shots=args.shots,
            num_trials=num_trials,
            stop_threshold=args.stop_threshold,
            max_qubits=args.max_qubits,
            seed=args.seed,
            capture_layout_n=None,
        )

        data = {
            "config": {
                "framework": f"Q-DICE (qdice-emulator {qdice_version})",
                "backend_kind": args.backend,
                "base_backend": base_backend_id,
                "distributed_architecture": architecture_desc,
                "link_regime": regime,
                "link_metadata": link_meta,
                "shots": args.shots,
                "num_trials": num_trials,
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
        generate_figures(
            data, target_dir, captured_layout_info=captured_info, ibm_backend=ibm_backend, show=args.show
        )
        all_results[regime] = data

    if len(regimes) > 1:
        generate_regime_comparison_figure(
            all_results,
            args.output_dir / "fig_regime_comparison.png",
            backend_kind=args.backend,
            show=args.show,
        )


if __name__ == "__main__":
    main()
