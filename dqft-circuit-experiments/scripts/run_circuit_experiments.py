"""
Run distributed QFT circuit experiments (Figures 15-19) from
Vernec, Silver, & Jacobsen, "Towards an Optimally Distributed Quantum Fourier
Transform Circuit" (arXiv:2606.18494v2) using the Q-DICE framework
(Silver, Vernec, & Jacobsen, arXiv:2606.11340), supporting both simulated and
hardware-targeted backends.

Default backend: a distributed **entanglement-mediated** system of two
**IonQ Forte Enterprise 1** (`ionq.qpu.forte-enterprise-1`, 36 all-to-all
trapped-ion qubits each, #AQ 36) processors stitched via `qdice.stitch_qpus()`
across a photonic interconnect `(0, 36)`:
  1. `qdice.stitch_qpus()` combines two independent 36-qubit all-to-all
     IonQ Forte Enterprise 1 QPUs (`dev0`: 0..35, `dev1`: 36..71) connected
     solely by the nonlocal photonic bridge `(0, 36)`.
  2. `qdice.distributed_aware_mapping()` pins communication ancillas to
     ports `(0, 36)` and maps data qubits strictly within their home QPU
     while auditing for zero cross-QPU SWAP leakage.
  3. `qdice.noise_models` + `qdice.reference_parameters` inject physically
     motivated entanglement-mediated two-qubit depolarizing noise (default
     `Main_et_al`, p=0.14, trapped-ion optical link) on `(0, 36)` on top of
     IonQ Forte Enterprise 1's calibrated intra-QPU noise (99.95% 1Q, 99.6%
     2Q native ZZ, 99.61% SPAM, T1=10s, T2=1s).

IBM FakeBrisbane (`--backend fake_brisbane`, sliced via `qdice.slice_qpu()`)
remains supported as an optional backend.

Run from dqft-circuit-experiments/ with:
    python scripts/run_circuit_experiments.py
    python scripts/run_circuit_experiments.py --regimes Main_et_al Pompili_et_al
    python scripts/run_circuit_experiments.py --backend fake_brisbane --regimes Chou_et_al Main_et_al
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
from matplotlib.patches import FancyBboxPatch
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.visualization import plot_circuit_layout
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdice.reference_parameters import (  # noqa: E402
    REFERENCE_NOISE_PARAMETERS,
    list_references,
)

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

_QFT_BUILDERS = {
    "gate_packed": qft_circuit_dist,
    "naive": qft_circuit_dist_naive,
}

_ENTANGLEMENT_REGIMES = sorted(list_references("Entanglement-Mediated").keys())

_REGIME_LABELS = {
    "Chou_et_al": "Hamiltonian (Chou et al.)",
    "Yan_et_al": "Hamiltonian (Yan et al.)",
    "IBM_Marrakesh_Calibration": "Hamiltonian (IBM Marrakesh)",
    "Main_et_al": "Entanglement (Main et al., p=0.14)",
    "Tsujimoto_et_al": "Entanglement (Tsujimoto et al., p=0.16)",
    "Pompili_et_al": "Entanglement (Pompili et al., p=0.20)",
    "Iuliano_et_al": "Entanglement (Iuliano et al., p=0.235)",
    "none": "Local Baseline (No Extra Link Noise)",
}

_BACKEND_DISPLAY_NAMES = {
    "ionq_forte_enterprise": f"2x {IONQ_FORTE_ENTERPRISE_SPECS.display_name}",
    "fake_brisbane": "Sliced IBM FakeBrisbane",
}


def _binomial_std_percent(fidelity_pct: float, shots: int) -> float:
    p = fidelity_pct / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / shots) if shots > 0 else 0.0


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


def _plot_ionq_distributed_layout(
    distributed_qpu,
    layout_map: dict[int, int],
    n_qubits: int,
    save_path: Path,
    show: bool = False,
):
    """
    Render Figure 15 for the stitched 2-QPU IonQ Forte Enterprise 1 architecture:
    two 36-qubit all-to-all trapped-ion modules (`dev0` and `dev1`) linked solely
    by the photonic entanglement-mediated interconnect `(0, 36)`.
    """
    fig, ax = plt.subplots(figsize=(11.5, 5.6))

    dev0_qubits = sorted(distributed_qpu.partitions["dev0"])
    dev1_qubits = sorted(distributed_qpu.partitions["dev1"])
    port0, port1 = distributed_qpu.nonlocal_edges[0]

    device_size = (n_qubits + 1) // 2
    n0 = min(n_qubits, device_size)
    phys_to_role: dict[int, tuple[str, str]] = {}
    for vq, pq in layout_map.items():
        if vq < n0:
            phys_to_role[pq] = (f"dev0[{vq}]", "data0")
        elif vq < n_qubits:
            phys_to_role[pq] = (f"dev1[{vq - n0}]", "data1")
        elif vq == n_qubits:
            phys_to_role[pq] = ("q_comm[0]", "port")
        else:
            phys_to_role[pq] = ("q_comm[1]", "port")

    centers = {"dev0": (-3.2, 0.0), "dev1": (3.2, 0.0)}
    radius = 2.05
    coords: dict[int, tuple[float, float]] = {}

    for idx, q in enumerate(dev0_qubits):
        theta = 2.0 * math.pi * idx / len(dev0_qubits)
        cx, cy = centers["dev0"]
        coords[q] = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))

    for idx, q in enumerate(dev1_qubits):
        theta = math.pi + 2.0 * math.pi * idx / len(dev1_qubits)
        cx, cy = centers["dev1"]
        coords[q] = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))

    for (cx, cy), fc, ec in [
        (centers["dev0"], "#eef5fc", "#1f77b4"),
        (centers["dev1"], "#fdf2ec", "#d95f02"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (cx - 2.65, cy - 2.65),
                5.3,
                5.3,
                boxstyle="round,pad=0.15,rounding_size=0.35",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.8,
                alpha=0.55,
                zorder=0,
            )
        )

    for qlist, color in [(dev0_qubits, "#1f77b4"), (dev1_qubits, "#d95f02")]:
        for i in range(len(qlist)):
            for step in (1, 5, 11, 18):
                j = (i + step) % len(qlist)
                x1, y1 = coords[qlist[i]]
                x2, y2 = coords[qlist[j]]
                ax.plot([x1, x2], [y1, y2], color=color, alpha=0.07, linewidth=0.5, zorder=1)
        active = [q for q in qlist if q in phys_to_role]
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                x1, y1 = coords[active[i]]
                x2, y2 = coords[active[j]]
                ax.plot([x1, x2], [y1, y2], color=color, alpha=0.75, linewidth=1.8, zorder=2)

    x0, y0 = coords[port0]
    x1, y1 = coords[port1]
    ax.plot([x0, x1], [y0, y1], color="#8c1d40", linestyle="--", linewidth=3.0, zorder=3)
    ax.annotate(
        f"Photonic Entanglement-Mediated\nNonlocal Link ({port0}, {port1})",
        xy=((x0 + x1) / 2.0, (y0 + y1) / 2.0 + 0.08),
        xytext=(0.0, 2.48),
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#8c1d40",
        arrowprops=dict(arrowstyle="->", color="#8c1d40", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#8c1d40", alpha=0.96),
        zorder=7,
    )

    for q, (x, y) in coords.items():
        if q not in phys_to_role:
            ax.scatter([x], [y], s=48, color="#d0d7de", edgecolor="#7d8590", linewidth=0.7, zorder=3)

    for part_name, role_kind, node_color in [
        ("dev0", "data0", "#1f77b4"),
        ("dev1", "data1", "#d95f02"),
    ]:
        cx, cy = centers[part_name]
        active_part = [
            q
            for q in sorted(distributed_qpu.partitions[part_name])
            if q in phys_to_role and phys_to_role[q][1] == role_kind
        ]
        active_part.sort(key=lambda q: math.atan2(coords[q][1] - cy, coords[q][0] - cx))
        placed: list[tuple[float, float]] = []
        for q in active_part:
            x, y = coords[q]
            role_label, _ = phys_to_role[q]
            ax.scatter([x], [y], s=190, color=node_color, edgecolor="white", linewidth=1.4, zorder=4)
            ang = math.atan2(y - cy, x - cx)
            label_ang = ang
            radial_inset = 0.68
            for prev_ang, prev_inset in placed:
                diff = math.atan2(math.sin(label_ang - prev_ang), math.cos(label_ang - prev_ang))
                if abs(diff) < 0.72:
                    label_ang = prev_ang + (0.72 if diff >= 0 else -0.72)
                    if abs(prev_inset - radial_inset) < 0.25:
                        radial_inset = 1.05
            placed.append((label_ang, radial_inset))
            lx = cx + (radius - radial_inset) * math.cos(label_ang)
            ly = cy + (radius - radial_inset) * math.sin(label_ang)
            ax.annotate(
                f"{role_label}\n(q{q})",
                xy=(x, y),
                xytext=(lx, ly),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=node_color, lw=1.1, alpha=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=node_color, alpha=0.95),
                zorder=6,
            )

    for q in (port0, port1):
        if q in phys_to_role:
            x, y = coords[q]
            role_label, _ = phys_to_role[q]
            ax.scatter(
                [x],
                [y],
                s=220,
                marker="D",
                color="#f5b700",
                edgecolor="#3b2c00",
                linewidth=1.6,
                zorder=5,
            )
            ax.text(
                x,
                y - 0.48,
                f"{role_label}\n(q{q})",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#8c6d00", alpha=0.95),
                zorder=6,
            )

    specs = IONQ_FORTE_ENTERPRISE_SPECS
    ax.text(
        centers["dev0"][0],
        -2.98,
        f"QPU 0 (dev0): {specs.display_name}\n36 All-to-All Trapped-Ion Qubits (q0-q35)",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#1f77b4",
    )
    ax.text(
        centers["dev1"][0],
        -2.98,
        f"QPU 1 (dev1): {specs.display_name}\n36 All-to-All Trapped-Ion Qubits (q36-q71)",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#d95f02",
    )

    ax.set_title(
        f"Distributed {n_qubits}-Qubit Gate-Packed dQFT Layout on 2x {specs.display_name} "
        f"(1Q: {specs.fidelity_1q * 100:.2f}%, 2Q: {specs.fidelity_2q * 100:.1f}%, "
        f"SPAM: {specs.fidelity_spam * 100:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlim(-6.3, 6.3)
    ax.set_ylim(-3.65, 3.35)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show() if show else plt.close(fig)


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
    builder = _QFT_BUILDERS[method]
    records: dict[str, dict] = {}
    captured_circuit = None
    captured_layout = None
    captured_qpu = None

    print(
        f"\n=== Running circuit experiment sweep [{backend_kind} | {regime_label}]: "
        f"{method} (shots={shots}, stop<{stop_threshold}%) ===",
        flush=True,
    )
    for n in range(1, max_qubits + 1):
        t0 = time.perf_counter()
        device_size = (n + 1) // 2
        exp_ebits = expected_ebit_count(n, device_size, method)

        if n == 1:
            bench = generate_compute_uncompute_circuits(n, 2, device_size, method=method)
            dist_qpu = distributed_qpu_factory(bench[0].num_qubits)
            core_map, audit = map_dqft_circuit(
                builder(n, 2, device_size), dist_qpu, expected_ebits=0, num_trials=num_trials, seed=seed
            )
            best_depth, qdice_layout = core_map.depth, {str(k): v for k, v in core_map.layout.items()}
            transpiled = [
                map_dqft_circuit(qc, dist_qpu, expected_ebits=0, num_trials=1, seed=seed + idx)[0].circuit
                for idx, qc in enumerate(bench)
            ]
        else:
            dist_qft = builder(n, 2, device_size)
            dist_qpu = distributed_qpu_factory(dist_qft.num_qubits)
            mapped, audit = map_dqft_circuit(
                dist_qft, dist_qpu, expected_ebits=exp_ebits, num_trials=num_trials, seed=seed
            )
            best_depth, qdice_layout = mapped.depth, {str(k): v for k, v in mapped.layout.items()}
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


def generate_figures(
    results_data: dict,
    output_dir: Path,
    *,
    captured_layout_info=None,
    ibm_backend=None,
    show: bool = False,
):
    """Generate Figures 15 (if layout info available) and 16-19 from `results_data`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gp = results_data.get("gate_packed", {})
    naive = results_data.get("naive", {})
    cfg = results_data.get("config", {})
    backend_kind = cfg.get("backend_kind", "ionq_forte_enterprise")
    backend_name = _BACKEND_DISPLAY_NAMES.get(backend_kind, cfg.get("base_backend", backend_kind))
    regime = cfg.get("link_regime", "Main_et_al")
    regime_label = _REGIME_LABELS.get(regime, regime)
    label = f"{backend_name} — {regime_label}"

    fig15_path = output_dir / "fig15_layout.png"
    if captured_layout_info is not None:
        captured_circuit, captured_layout, captured_qpu = captured_layout_info
        if backend_kind == "ionq_forte_enterprise" and captured_layout is not None and captured_qpu is not None:
            _plot_ionq_distributed_layout(
                captured_qpu, captured_layout, n_qubits=4, save_path=fig15_path, show=show
            )
        elif captured_circuit is not None and ibm_backend is not None:
            fig15 = plot_circuit_layout(captured_circuit, ibm_backend, view="physical")
            fig15.savefig(fig15_path, dpi=200, bbox_inches="tight")
            plt.show() if show else plt.close(fig15)
    elif backend_kind == "ionq_forte_enterprise" and "4" in gp and "qdice_layout" in gp["4"]:
        layout_map = {int(k): v for k, v in gp["4"]["qdice_layout"].items()}
        _plot_ionq_distributed_layout(
            stitch_ionq_backend(n_devices=2), layout_map, n_qubits=4, save_path=fig15_path, show=show
        )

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
        thresh = cfg.get("stop_threshold", 1.0)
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
    backend_kind: str = "ionq_forte_enterprise",
    show: bool = False,
):
    """Compare Gate-Packed vs. Naive fidelity and gate-packing gain across link regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    all_sizes: set[int] = set()
    all_deltas: list[float] = []
    for idx, (key, data) in enumerate(regime_results.items()):
        label = _REGIME_LABELS.get(key, key)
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
    ax2.set_ylim(-0.5, max((max(all_deltas) if all_deltas else 5.0) * 1.25, 1.0))
    ax2.set_xlabel("Number of Qubits ($n$)")
    ax2.set_ylabel("Gate-Packing Gain $F_{\\mathrm{GP}} - F_{\\mathrm{Naive}}$ (pp)")
    ax2.set_title("Fidelity Advantage of Gate Packing Across Link Regimes")
    ax2.grid(True, alpha=0.4)
    ax2.legend(fontsize=8, loc="upper right")

    backend_display = _BACKEND_DISPLAY_NAMES.get(backend_kind, backend_kind)
    fig.suptitle(
        f"Distributed QFT Circuit Experiments — {backend_display}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show() if show else plt.close(fig)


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
    monolithic_qpu = None
    ionq_distributed_qpu = None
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

        label = _REGIME_LABELS.get(regime, regime)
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
                "framework": "Q-DICE (qdice-emulator 0.1.0)",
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
