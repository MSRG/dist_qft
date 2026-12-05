"""
Plotting helpers for distributed QFT circuit experiments and fidelity analyses.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from qiskit.visualization import plot_circuit_layout

from .circuit import default_device_size
from .qdice_adapter import IONQ_FORTE_ENTERPRISE_SPECS, stitch_ionq_backend

REGIME_LABELS = {
    "Chou_et_al": "Hamiltonian (Chou et al.)",
    "Yan_et_al": "Hamiltonian (Yan et al.)",
    "IBM_Marrakesh_Calibration": "Hamiltonian (IBM Marrakesh)",
    "Main_et_al": "Entanglement (Main et al., p=0.14)",
    "Tsujimoto_et_al": "Entanglement (Tsujimoto et al., p=0.16)",
    "Pompili_et_al": "Entanglement (Pompili et al., p=0.20)",
    "Iuliano_et_al": "Entanglement (Iuliano et al., p=0.235)",
    "none": "Local Baseline (No Extra Link Noise)",
}

BACKEND_DISPLAY_NAMES = {
    "ionq_forte_enterprise": f"2x {IONQ_FORTE_ENTERPRISE_SPECS.display_name}",
    "fake_brisbane": "Sliced IBM FakeBrisbane",
}


def _finalize_figure(fig, save_path: str | Path | None = None, show: bool = True):
    """Save figure if requested, then show or close it."""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_fidelity_vs_size(
    fidelities_by_size: dict,
    title: str = "Distributed QFT Fidelities",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Line plot of fidelity (%) against qubit count (Fig. 16)."""
    sizes = sorted(fidelities_by_size.keys())
    fig = plt.figure(figsize=(4.5, 5.5))
    plt.plot(sizes, [fidelities_by_size[s] for s in sizes], marker="o", linestyle="-")
    plt.xlim(min(sizes), max(sizes))
    plt.xticks(sizes)
    plt.ylim(0, 100)
    plt.xlabel("Number of Qubits")
    plt.ylabel("Fidelity (%)")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def plot_fidelity_vs_inputs(
    inputs: list,
    fidelities: list,
    yerr: list,
    title: str = "Fidelity vs. QFT Inputs",
    ylim: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Errorbar plot of per-input output fidelity (%) across basis inputs (Fig. 18)."""
    fig = plt.figure(figsize=(6, 4.5))
    plt.errorbar(inputs, fidelities, yerr=np.array(yerr), marker=".", ecolor="red")
    plt.xlabel("Input")
    plt.ylabel("Fidelity (%)")
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    else:
        top = max(f + e for f, e in zip(fidelities, yerr)) if fidelities else 10.0
        plt.ylim(0, min(100.0, max(10.0, top * 1.15)))
    plt.grid(True)
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def plot_fidelity_vs_size_with_error(
    sizes: list,
    fidelities: list,
    yerr: list,
    title: str = "Fidelity vs. QFT Size",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Errorbar plot of fidelity (%) against qubit count (Fig. 19)."""
    fig = plt.figure(figsize=(5, 5))
    plt.errorbar(sizes, fidelities, yerr=np.array(yerr), ecolor="red")
    plt.xticks(sizes)
    plt.ylim(0, 100)
    plt.xlabel("Number of Qubits")
    plt.ylabel("Fidelity (%)")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def plot_fidelity_method_comparison(
    sizes_naive: list,
    naive_fidelity: list,
    gate_packing_fidelity: list,
    sizes_gate_packing: list | None = None,
    title: str = "Fidelity vs. QFT Size",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Compare fidelity (%) between the naive and gate-packing methods (Fig. 17)."""
    gp_sizes = sizes_gate_packing if sizes_gate_packing is not None else sizes_naive
    all_sizes = sorted(set(sizes_naive) | set(gp_sizes))
    fig = plt.figure(figsize=(5, 5))
    plt.plot(sizes_naive, naive_fidelity, marker="o", label="Naive Method")
    plt.plot(gp_sizes, gate_packing_fidelity, marker="s", label="Gate Packing")
    plt.xticks(all_sizes)
    plt.ylim(0, 100)
    plt.xlabel("Number of Qubits")
    plt.ylabel("Fidelity (%)")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def plot_ionq_distributed_layout(
    distributed_qpu,
    layout_map: dict[int, int],
    n_qubits: int,
    save_path: str | Path | None = None,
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

    n0 = min(n_qubits, default_device_size(n_qubits))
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
    _finalize_figure(fig, save_path=save_path, show=show)


def generate_figures(
    results_data: dict,
    output_dir: Path,
    *,
    captured_layout_info=None,
    ibm_backend=None,
    show: bool = False,
):
    """Generate Figures 15 (if layout info available) and 16-19 from `results_data`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gp = results_data.get("gate_packed", {})
    naive = results_data.get("naive", {})
    cfg = results_data.get("config", {})
    backend_kind = cfg.get("backend_kind", "ionq_forte_enterprise")
    backend_name = BACKEND_DISPLAY_NAMES.get(backend_kind, cfg.get("base_backend", backend_kind))
    regime = cfg.get("link_regime", "Main_et_al")
    regime_label = REGIME_LABELS.get(regime, regime)
    label = f"{backend_name} — {regime_label}"

    fig15_path = output_dir / "fig15_layout.png"
    if captured_layout_info is not None:
        captured_circuit, captured_layout, captured_qpu = captured_layout_info
        if backend_kind == "ionq_forte_enterprise" and captured_layout is not None and captured_qpu is not None:
            plot_ionq_distributed_layout(
                captured_qpu, captured_layout, n_qubits=4, save_path=fig15_path, show=show
            )
        elif captured_circuit is not None and ibm_backend is not None:
            fig15 = plot_circuit_layout(captured_circuit, ibm_backend, view="physical")
            _finalize_figure(fig15, save_path=fig15_path, show=show)
    elif backend_kind == "ionq_forte_enterprise" and "4" in gp and "qdice_layout" in gp["4"]:
        layout_map = {int(k): v for k, v in gp["4"]["qdice_layout"].items()}
        plot_ionq_distributed_layout(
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
        label = REGIME_LABELS.get(key, key)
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

    backend_display = BACKEND_DISPLAY_NAMES.get(backend_kind, backend_kind)
    fig.suptitle(
        f"Distributed QFT Circuit Experiments — {backend_display}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    _finalize_figure(fig, save_path=output_path, show=show)
