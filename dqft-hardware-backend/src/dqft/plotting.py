"""
Plotting helpers for the layout-search and fidelity analyses.

Each function takes the data to plot as arguments rather than reading
global state, so the same helpers can be reused across the demo scripts
and for reproducing the write-up figures with different datasets.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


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


def plot_layout_depth_histogram(
    results: dict,
    title: str = "Circuit Depth vs. Qubit Layout",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """
    Bar chart of transpiled circuit depth for each random layout trial.

    Args:
        results: dict {layout description string: transpiled circuit depth},
            as returned by `layout.run_random_layout_experiments`.
    """
    fig = plt.figure(figsize=(14, 6))
    labels = list(results.keys())
    depths = list(results.values())

    plt.bar(range(len(labels)), depths, tick_label=range(len(labels)))
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    plt.ylabel("Transpiled Circuit Depth")
    plt.xlabel("Qubit Layout")
    plt.title(title)
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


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


def plot_runtime_comparison(
    sizes: list,
    naive_runtime: list,
    gate_packing_runtime: list,
    title: str = "Circuit Runtime vs. QFT Size",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Compare device runtime (s) between the naive and gate-packing methods (Fig. 20)."""
    fig = plt.figure()
    plt.plot(sizes, naive_runtime, label="Naive Method")
    plt.plot(sizes, gate_packing_runtime, label="Gate Packing Method")
    plt.xlabel("Number of Qubits")
    plt.ylabel("Quantum Device Runtime (s)")
    plt.legend()
    plt.grid(True)
    plt.title(title)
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



