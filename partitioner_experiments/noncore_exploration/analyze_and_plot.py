"""Generate comparison charts and split reports for main experiments and audits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from partitioner_experiments.noncore_exploration.partitioners import METHODS
from partitioner_experiments.noncore_exploration.run_experiments import aggregate_exp2_summary

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"
AUDITS_DIR = BASE_DIR / "audits"
AUDITS_RESULTS_DIR = AUDITS_DIR / "results"

VARIANT_STYLES = (
    ("qiskit_opt1_fwd", "#dd8452", "Qiskit fwd (QK-fwd)"),
    ("qiskit_opt1_rev", "#c44e52", "Qiskit rev (QK-rev)"),
    ("pytket_dqc_exact", "#55a868", "Pytket exact (TK)"),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file_handle:
        return list(csv.DictReader(file_handle))


def _active_variants(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    present = {row["variant"] for row in rows}
    return [
        (variant_key, color, label)
        for variant_key, color, label in VARIANT_STYLES
        if variant_key in present
    ]


def _fmt_num(val: float | int | str, is_mean: bool = False, signed: bool = False) -> str:
    if val == "" or val is None:
        return "-"
    float_val = float(val)
    if not is_mean or abs(float_val - round(float_val)) < 1e-6:
        int_val = int(round(float_val))
        return f"{int_val:+d}" if signed else f"{int_val}"
    return f"{float_val:+.1f}" if signed else f"{float_val:.1f}"


def _plot_few_qpus_comparison(
    summary_rows: list[dict[str, str]], num_partitions: int, metric: str, stat: str = "mean"
) -> None:
    """Plot pre- or post-extraction cost vs num_qubits for num_partitions QPUs using mean or min across runs."""
    sub = [
        row
        for row in summary_rows
        if row["suite"] == "few_qpus" and int(row["num_partitions"]) == num_partitions
    ]
    if not sub:
        return
    qubit_counts = sorted({int(row["num_qubits"]) for row in sub})
    variants = _active_variants(sub)
    num_runs = max(int(row.get("num_runs", 1)) for row in sub)
    multi = num_runs > 1

    fig, axes = plt.subplots(2, 4, figsize=(19, 8))
    axes = axes.flatten()
    x_positions = np.arange(len(qubit_counts))
    num_bars = 1 + len(variants)
    width = 0.8 / num_bars

    col_stat = f"cost_{metric}_{stat}"
    col_min = f"cost_{metric}_min"
    col_mean = f"cost_{metric}_mean"
    col_core = f"core_plus_extra_{metric}_{stat}"
    col_core_min = f"core_plus_extra_{metric}_min"
    col_core_fallback = "core_plus_extra_pre" if metric == "pre" else "core_plus_extra_post"

    for idx, method in enumerate(METHODS):
        ax = axes[idx]
        offsets = (np.arange(num_bars) - (num_bars - 1) / 2.0) * width
        core_vals = []
        core_min_vals = []
        for num_qubits in qubit_counts:
            match = [row for row in sub if int(row["num_qubits"]) == num_qubits and row["method"] == method]
            cval = match[0].get(col_core, "") or match[0].get(col_core_fallback, "") if match else ""
            cmval = match[0].get(col_core_min, "") or cval if match else ""
            core_vals.append(float(cval) if cval != "" else np.nan)
            core_min_vals.append(float(cmval) if cmval != "" else np.nan)
        ax.bar(x_positions + offsets[0], core_vals, width, label="Core + extra SWAPs", color="#4c72b0")
        if multi and stat == "mean":
            ax.scatter(
                x_positions + offsets[0],
                core_min_vals,
                color="black",
                marker="v",
                s=16,
                zorder=5,
                label="Min across runs",
            )

        for variant_idx, (variant, color, label) in enumerate(variants, start=1):
            vals = []
            min_vals = []
            for num_qubits in qubit_counts:
                match = [
                    row
                    for row in sub
                    if int(row["num_qubits"]) == num_qubits
                    and row["method"] == method
                    and row["variant"] == variant
                ]
                if match and match[0].get(col_stat, "") != "":
                    vals.append(float(match[0][col_stat]))
                    min_vals.append(
                        float(match[0][col_min]) if match[0].get(col_min, "") != "" else np.nan
                    )
                else:
                    vals.append(np.nan)
                    min_vals.append(np.nan)
            ax.bar(x_positions + offsets[variant_idx], vals, width, label=label, color=color)
            if multi and stat == "mean":
                ax.scatter(
                    x_positions + offsets[variant_idx],
                    min_vals,
                    color="black",
                    marker="v",
                    s=16,
                    zorder=5,
                )

        ax.set_title(method)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(qubit_counts)
        if idx >= 4:
            ax.set_xlabel("Number of qubits (n)")
        ax.set_ylabel("E-bits")
        ax.grid(axis="y", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7)

    # Panel 8: best analytical non-core baselines vs best transpiled (mean & min)
    ax = axes[-1]
    gate_packed_vals, detached_gate_vals, two_phase_vals, best_mean_vals, best_min_vals = [], [], [], [], []
    for num_qubits in qubit_counts:
        rows_mean = [
            row for row in sub if int(row["num_qubits"]) == num_qubits and row.get(col_mean, "") != ""
        ]
        rows_min = [
            row for row in sub if int(row["num_qubits"]) == num_qubits and row.get(col_min, "") != ""
        ]
        ref = rows_mean[0] if rows_mean else rows_min[0]
        gate_packed_vals.append(int(ref["analytical_gate_packed_noncore"]))
        detached_gate_vals.append(int(ref["analytical_detached_gate_noncore"]))
        two_phase_vals.append(int(ref["analytical_two_phase_lb"]))
        best_mean_vals.append(min(float(row[col_mean]) for row in rows_mean) if rows_mean else np.nan)
        best_min_vals.append(min(float(row[col_min]) for row in rows_min) if rows_min else np.nan)
    ax.plot(qubit_counts, gate_packed_vals, marker="o", label="GATE_PACKED + n/2")
    ax.plot(qubit_counts, detached_gate_vals, marker="s", label="DETACHED_GATE + n/2")
    ax.plot(qubit_counts, two_phase_vals, marker="^", label="Two-pass (LB)")
    if multi:
        ax.plot(qubit_counts, best_mean_vals, marker="*", linewidth=2, label="Best transpiled (mean)")
        ax.plot(qubit_counts, best_min_vals, marker="D", linewidth=1.8, linestyle="--", label="Best transpiled (min)")
    else:
        ax.plot(qubit_counts, best_mean_vals, marker="*", linewidth=2, label="Best transpiled")
    ax.set_title("Best Transpiled vs Analytical")
    ax.set_xticks(qubit_counts)
    ax.set_xlabel("Number of qubits (n)")
    ax.set_ylabel("E-bits")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    stat_title = f"Mean across {num_runs} runs (▼ = min)" if (multi and stat == "mean") else (
        f"Min across {num_runs} runs" if multi else "Single run"
    )
    fig.suptitle(
        f"Non-Core QFT ({num_partitions} QPUs) — {metric.upper()}-Extraction E-bit Cost ({stat_title})",
        fontsize=13,
    )
    fig.tight_layout()
    suffix = "" if stat == "mean" else f"_{stat}"
    fig.savefig(PLOTS_DIR / f"few_qpus_{num_partitions}qpus_{metric}{suffix}.png", dpi=150)
    plt.close(fig)


def _plot_many_qpus_comparison(
    summary_rows: list[dict[str, str]], metric: str, stat: str = "mean"
) -> None:
    suite_rows = [row for row in summary_rows if row["suite"] == "many_qpus"]
    if not suite_rows:
        return
    partition_counts = sorted({int(row["num_partitions"]) for row in suite_rows})
    variants = _active_variants(suite_rows)
    num_runs = max(int(row.get("num_runs", 1)) for row in suite_rows)
    multi = num_runs > 1

    fig, axes = plt.subplots(2, 4, figsize=(19, 8))
    axes = axes.flatten()
    x_positions = np.arange(len(partition_counts))
    num_bars = 1 + len(variants)
    width = 0.8 / num_bars

    col_stat = f"cost_{metric}_{stat}"
    col_min = f"cost_{metric}_min"
    col_mean = f"cost_{metric}_mean"
    col_core = f"core_plus_extra_{metric}_{stat}"
    col_core_min = f"core_plus_extra_{metric}_min"
    col_core_fallback = "core_plus_extra_pre" if metric == "pre" else "core_plus_extra_post"

    for idx, method in enumerate(METHODS):
        ax = axes[idx]
        offsets = (np.arange(num_bars) - (num_bars - 1) / 2.0) * width
        core_vals = []
        core_min_vals = []
        for num_partitions in partition_counts:
            match = [
                row
                for row in suite_rows
                if int(row["num_partitions"]) == num_partitions and row["method"] == method
            ]
            core_val = match[0].get(col_core, "") or match[0].get(col_core_fallback, "") if match else ""
            core_min_val = match[0].get(col_core_min, "") or core_val if match else ""
            core_vals.append(float(core_val) if core_val != "" else np.nan)
            core_min_vals.append(float(core_min_val) if core_min_val != "" else np.nan)
        ax.bar(x_positions + offsets[0], core_vals, width, label="Core + extra SWAPs", color="#4c72b0")
        if multi and stat == "mean":
            ax.scatter(
                x_positions + offsets[0],
                core_min_vals,
                color="black",
                marker="v",
                s=16,
                zorder=5,
                label="Min across runs",
            )

        for variant_idx, (variant, color, label) in enumerate(variants, start=1):
            vals = []
            min_vals = []
            for num_partitions in partition_counts:
                match = [
                    row
                    for row in suite_rows
                    if int(row["num_partitions"]) == num_partitions
                    and row["method"] == method
                    and row["variant"] == variant
                ]
                if match and match[0].get(col_stat, "") != "":
                    vals.append(float(match[0][col_stat]))
                    min_vals.append(
                        float(match[0][col_min]) if match[0].get(col_min, "") != "" else np.nan
                    )
                else:
                    vals.append(np.nan)
                    min_vals.append(np.nan)
            ax.bar(x_positions + offsets[variant_idx], vals, width, label=label, color=color)
            if multi and stat == "mean":
                ax.scatter(
                    x_positions + offsets[variant_idx],
                    min_vals,
                    color="black",
                    marker="v",
                    s=16,
                    zorder=5,
                )

        ax.set_title(method)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(partition_counts)
        if idx >= 4:
            ax.set_xlabel("Number of 8-qubit QPUs (m)")
        ax.set_ylabel("E-bits")
        ax.grid(axis="y", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7)

    ax = axes[-1]
    gate_packed_vals, detached_gate_vals, two_phase_vals, best_mean_vals, best_min_vals = [], [], [], [], []
    for num_partitions in partition_counts:
        rows_mean = [
            row
            for row in suite_rows
            if int(row["num_partitions"]) == num_partitions and row.get(col_mean, "") != ""
        ]
        rows_min = [
            row
            for row in suite_rows
            if int(row["num_partitions"]) == num_partitions and row.get(col_min, "") != ""
        ]
        ref = rows_mean[0] if rows_mean else rows_min[0]
        gate_packed_vals.append(int(ref["analytical_gate_packed_noncore"]))
        detached_gate_vals.append(int(ref["analytical_detached_gate_noncore"]))
        two_phase_vals.append(int(ref["analytical_two_phase_lb"]))
        best_mean_vals.append(min(float(row[col_mean]) for row in rows_mean) if rows_mean else np.nan)
        best_min_vals.append(min(float(row[col_min]) for row in rows_min) if rows_min else np.nan)
    ax.plot(partition_counts, gate_packed_vals, marker="o", label="GATE_PACKED + n/2")
    ax.plot(partition_counts, detached_gate_vals, marker="s", label="DETACHED_GATE + n/2")
    ax.plot(partition_counts, two_phase_vals, marker="^", label="Two-pass (LB)")
    if multi:
        ax.plot(partition_counts, best_mean_vals, marker="*", linewidth=2, label="Best transpiled (mean)")
        ax.plot(partition_counts, best_min_vals, marker="D", linewidth=1.8, linestyle="--", label="Best transpiled (min)")
    else:
        ax.plot(partition_counts, best_mean_vals, marker="*", linewidth=2, label="Best transpiled")
    ax.set_title("Best Transpiled vs Analytical")
    ax.set_xticks(partition_counts)
    ax.set_xlabel("Number of 8-qubit QPUs (m)")
    ax.set_ylabel("E-bits")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    stat_title = f"Mean across {num_runs} runs (▼ = min)" if (multi and stat == "mean") else (
        f"Min across {num_runs} runs" if multi else "Single run"
    )
    fig.suptitle(
        f"Non-Core QFT (Many 8-qubit QPUs) — {metric.upper()}-Extraction E-bit Cost ({stat_title})",
        fontsize=13,
    )
    fig.tight_layout()
    suffix = "" if stat == "mean" else f"_{stat}"
    fig.savefig(PLOTS_DIR / f"many_qpus_{metric}{suffix}.png", dpi=150)
    plt.close(fig)


def _plot_delta_heatmap(summary_rows: list[dict[str, str]], stat: str = "mean", relative: bool = False) -> None:
    """Plot heatmap of delta = transpiled - (core + extra SWAPs) (or relative % change) across canonical configs."""
    variants = [variant_key for variant_key, _, _ in _active_variants(summary_rows)]
    filtered_rows = [row for row in summary_rows if row["variant"] in variants]
    if not filtered_rows:
        return
    num_runs = max(int(row.get("num_runs", 1)) for row in filtered_rows)

    col_keys = sorted(
        {(row["suite"], int(row["num_partitions"]), int(row["num_qubits"])) for row in filtered_rows},
        key=lambda item: (0 if item[0] == "few_qpus" else 1, item[1], item[2]),
    )
    row_keys = [(method, variant) for method in METHODS for variant in variants]

    short_labels = {
        "qiskit_opt1_fwd": "QK-fwd",
        "qiskit_opt1_rev": "QK-rev",
        "pytket_dqc_exact": "TK",
    }

    kind_label = "Relative Change (%)" if relative else "Delta"
    fig, axes = plt.subplots(1, 2, figsize=(23, 10), sharey=True)
    for ax, phase, title in zip(
        axes,
        ("pre", "post"),
        (
            f"Pre-Extraction {kind_label} ({stat.upper()}, {num_runs} runs)",
            f"Post-Extraction {kind_label} ({stat.upper()}, {num_runs} runs)",
        ),
    ):
        metric = f"delta_{phase}_{stat}"
        base_metric = f"core_plus_extra_{phase}_{stat}"
        matrix = np.full((len(row_keys), len(col_keys)), np.nan)
        status_matrix: list[list[str]] = [["" for _ in col_keys] for _ in row_keys]
        for row_idx, (method_name, variant_name) in enumerate(row_keys):
            for col_idx, (suite, num_partitions, num_qubits) in enumerate(col_keys):
                match = [
                    row
                    for row in filtered_rows
                    if row["suite"] == suite
                    and int(row["num_partitions"]) == num_partitions
                    and int(row["num_qubits"]) == num_qubits
                    and row["method"] == method_name
                    and row["variant"] == variant_name
                ]
                if match:
                    status_matrix[row_idx][col_idx] = match[0].get("non_ok_statuses", "")
                    if match[0].get(metric, "") != "":
                        val = float(match[0][metric])
                        if relative:
                            base_str = match[0].get(base_metric, "")
                            base_val = float(base_str) if base_str != "" else 0.0
                            if base_val != 0.0:
                                matrix[row_idx, col_idx] = 100.0 * val / base_val
                        else:
                            matrix[row_idx, col_idx] = val

        vmax = (
            max(10, int(np.nanpercentile(np.abs(matrix[~np.isnan(matrix)]), 95)))
            if not np.all(np.isnan(matrix))
            else 10
        )
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for row_idx in range(len(row_keys)):
            for col_idx in range(len(col_keys)):
                val = matrix[row_idx, col_idx]
                if np.isnan(val):
                    status = status_matrix[row_idx][col_idx]
                    cell_label = (
                        "PERR"
                        if "partitioner_error" in status
                        else ("ERR" if "extractor_error" in status else ("TO" if "timeout" in status else "-"))
                    )
                elif relative:
                    cell_label = f"{val:+.1f}%"
                else:
                    cell_label = _fmt_num(val, is_mean=(stat == "mean"), signed=True)
                ax.text(col_idx, row_idx, cell_label, ha="center", va="center", fontsize=5.8 if relative else 6.2)
        ax.set_xticks(np.arange(len(col_keys)))
        ax.set_xticklabels(
            [
                f"{'F' if suite == 'few_qpus' else 'M'}\nm={num_partitions}\nn={num_qubits}"
                for suite, num_partitions, num_qubits in col_keys
            ],
            fontsize=7,
        )
        for col_idx in range(1, len(col_keys)):
            prev_suite, prev_partitions, _ = col_keys[col_idx - 1]
            curr_suite, curr_partitions, _ = col_keys[col_idx]
            if curr_suite != prev_suite or (curr_suite == "few_qpus" and curr_partitions != prev_partitions):
                ax.axvline(col_idx - 0.5, color="black", linewidth=1.2)
        for row_idx in range(1, len(row_keys)):
            if row_keys[row_idx][0] != row_keys[row_idx - 1][0]:
                ax.axhline(row_idx - 0.5, color="black", linewidth=1.2)
        ax.set_title(f"{title} (negative = beats matched core + extra SWAPs)")
        colorbar = fig.colorbar(image, ax=ax, shrink=0.8)
        if relative:
            colorbar.set_label("% change vs core + extra SWAPs")

    axes[0].set_yticks(np.arange(len(row_keys)))
    axes[0].set_yticklabels(
        [f"{method} ({short_labels.get(variant, variant)})" for method, variant in row_keys],
        fontsize=8,
    )
    fig.tight_layout()
    prefix = "rel_delta_vs_core_plus_extra" if relative else "delta_vs_core_plus_extra"
    out_name = f"{prefix}.png" if stat == "mean" else f"{prefix}_{stat}.png"
    fig.savefig(PLOTS_DIR / out_name, dpi=150)
    plt.close(fig)


def _plot_mechanism_scatter(summary_rows: list[dict[str, str]]) -> None:
    """Scatter plot of mean mirror-pair SWAP co-location fraction vs mean e-bit delta."""
    variants = [variant_key for variant_key, _, _ in _active_variants(summary_rows)]
    filtered_rows = [
        row
        for row in summary_rows
        if row["variant"] in variants and row.get("delta_pre_mean", "") != ""
    ]
    if not filtered_rows:
        return
    num_runs = max(int(row.get("num_runs", 1)) for row in filtered_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(
        axes, ("delta_pre_mean", "delta_post_mean"), ("Pre-Extraction (Mean)", "Post-Extraction (Mean)")
    ):
        for method in METHODS:
            points = [row for row in filtered_rows if row["method"] == method and row.get(metric, "") != ""]
            if not points:
                continue
            x_values = [float(row["swap_colocation_frac_mean"]) for row in points]
            y_values = [float(row[metric]) for row in points]
            ax.scatter(x_values, y_values, label=method, alpha=0.8)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(f"Mean Mirror-Pair SWAP Co-Location Fraction ({num_runs} runs)")
        ax.set_ylabel("Mean Delta vs Core + extra SWAPs (e-bits)")
        ax.set_title(f"{title}: Co-Location vs Savings")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "mechanism_colocation_vs_savings.png", dpi=150)
    plt.close(fig)


def _append_scaling_table(
    lines: list[str],
    summary_rows: list[dict[str, str]],
    variants: list[str],
    stat: str,
    heading: str,
) -> None:
    vshort = {"qiskit_opt1_fwd": "QK-fwd", "qiskit_opt1_rev": "QK-rev", "pytket_dqc_exact": "TK"}
    v_hdr = " / ".join(vshort[v] for v in variants)
    is_mean = stat == "mean"
    cpre_k = f"cost_pre_{stat}"
    cpost_k = f"cost_post_{stat}"
    dpre_k = f"delta_pre_{stat}"
    dpost_k = f"delta_post_{stat}"

    lines.append(f"\n## {heading}\n")
    lines.append(
        f"| Suite | m | n | Method | Core (pre/post) | Extra SWAPs | Core+extra (pre/post) | Pre ({v_hdr}) | Post ({v_hdr}) | Δ_pre ({v_hdr}) | Δ_post ({v_hdr}) |"
    )
    lines.append("|---|---:|---:|---|---|---|---|---|---|---|---|")
    grouped: dict[tuple[str, int, int, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for r in summary_rows:
        grouped[(r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["method"])][r["variant"]] = r
    for (suite, m, n, method) in sorted(
        grouped.keys(),
        key=lambda t: (0 if t[0] == "few_qpus" else 1, t[1], t[2], METHODS.index(t[3])),
    ):
        vmap = grouped[(suite, m, n, method)]
        ref = next(iter(vmap.values()))
        c_pre_val = ref.get(f"core_pre_{stat}", "") or ref.get("core_pre", "")
        c_post_val = ref.get(f"core_post_{stat}", "") or ref.get("core_post", "")
        extra_val = ref.get(f"core_extra_swap_ebits_{stat}", "") or ref.get("core_extra_swap_ebits_mean", "")
        cpe_pre_val = ref.get(f"core_plus_extra_pre_{stat}", "") or ref.get("core_plus_extra_pre", "")
        cpe_post_val = ref.get(f"core_plus_extra_post_{stat}", "") or ref.get("core_plus_extra_post", "")
        core_raw_str = f"{_fmt_num(c_pre_val, is_mean=is_mean)}/{_fmt_num(c_post_val, is_mean=is_mean)}"
        extra_str = _fmt_num(extra_val, is_mean=is_mean)
        core_str = f"{_fmt_num(cpe_pre_val, is_mean=is_mean)}/{_fmt_num(cpe_post_val, is_mean=is_mean)}"
        pre_vals, post_vals, dpre_vals, dpost_vals = [], [], [], []
        for v in variants:
            rv = vmap.get(v, {})
            if not rv:
                pre_vals.append("-")
                post_vals.append("-")
                dpre_vals.append("-")
                dpost_vals.append("-")
            elif rv.get(cpre_k, "") == "":
                pre_vals.append("PERR")
                post_vals.append("PERR")
                dpre_vals.append("PERR")
                dpost_vals.append("PERR")
            else:
                pre_vals.append(_fmt_num(rv[cpre_k], is_mean=is_mean))
                dpre_vals.append(_fmt_num(rv.get(dpre_k, ""), is_mean=is_mean, signed=True))
                if rv.get(cpost_k, "") != "":
                    post_vals.append(_fmt_num(rv[cpost_k], is_mean=is_mean))
                    dpost_vals.append(_fmt_num(rv.get(dpost_k, ""), is_mean=is_mean, signed=True))
                else:
                    st = rv.get("non_ok_statuses", "")
                    tag = "ERR" if "extractor_error" in st else "TO"
                    post_vals.append(tag)
                    dpost_vals.append(tag)
        lines.append(
            f"| {suite} | {m} | {n} | {method} | {core_raw_str} | {extra_str} | {core_str} | "
            f"{'/'.join(pre_vals)} | {'/'.join(post_vals)} | {'/'.join(dpre_vals)} | {'/'.join(dpost_vals)} |"
        )
    lines.append("")


def generate_main_report() -> None:
    """Generate plots and report.md strictly for main scaling & mechanism experiments (Exp 2 & 3)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    exp2_rows = _read_csv(RESULTS_DIR / "exp2_scaling.csv")
    summary_path = RESULTS_DIR / "exp2_scaling_summary.csv"
    if summary_path.exists():
        summary_rows = _read_csv(summary_path)
    elif exp2_rows:
        summary_rows = [{k: str(v) for k, v in r.items()} for r in aggregate_exp2_summary(exp2_rows)]
    else:
        summary_rows = []
    mech_path = RESULTS_DIR / "exp3_mechanism.json"
    mech = json.loads(mech_path.read_text(encoding="utf-8")) if mech_path.exists() else {}

    num_seeds = mech.get("num_seeds", 1)
    seeds = mech.get("seeds", [])
    multi = num_seeds > 1

    if summary_rows:
        for stat in (("mean", "min") if multi else ("mean",)):
            _plot_few_qpus_comparison(summary_rows, 2, "pre", stat=stat)
            _plot_few_qpus_comparison(summary_rows, 2, "post", stat=stat)
            _plot_few_qpus_comparison(summary_rows, 4, "pre", stat=stat)
            _plot_few_qpus_comparison(summary_rows, 4, "post", stat=stat)
            _plot_many_qpus_comparison(summary_rows, "pre", stat=stat)
            _plot_many_qpus_comparison(summary_rows, "post", stat=stat)
            _plot_delta_heatmap(summary_rows, stat=stat)
            _plot_delta_heatmap(summary_rows, stat=stat, relative=True)
        _plot_mechanism_scatter(summary_rows)

    lines: list[str] = []
    lines.append("# Non-Core QFT Transpiled Partitioning — Main Experiments Report (Exp 2 & 3)\n")

    lines.append("## Executive Summary\n")
    if mech:
        mean_agg = mech.get("mean_aggregation", {})
        min_agg = mech.get("min_aggregation", {})
        total_cfgs = mech.get("total_configs", len(summary_rows))
        total_runs = mech.get("total_runs_analyzed", len(exp2_rows))
        lines.append(
            f"- **Runs per configuration:** **{num_seeds}** (seeds: `{', '.join(str(s) for s in seeds)}`; matched across both core and non-core QFT)\n"
            f"- **Baseline definition (`core + extra`):** Core QFT cost plus `+2` e-bits for each mirror SWAP pair `(i, n-1-i)` whose qubits end up on different QPUs in the core partitioner's final qubit-to-QPU readout.\n"
            f"- **Total configurations:** {total_cfgs} ({total_runs} individual runs)\n"
            f"- **Average across runs (Mean) beating matched same-method `core + extra SWAPs` (Mean):** "
            f"**{mean_agg.get('num_wins_pre', 0)} / {total_cfgs}** pre-extraction, "
            f"**{mean_agg.get('num_wins_post', 0)} / {total_cfgs}** post-extraction\n"
            f"- **Minimum across runs (Min) beating matched same-method `core + extra SWAPs` (Min):** "
            f"**{min_agg.get('num_wins_pre', 0)} / {total_cfgs}** pre-extraction, "
            f"**{min_agg.get('num_wins_post', 0)} / {total_cfgs}** post-extraction\n"
            f"- *(Reference: beating `core + floor(n/2)` — Mean: {mean_agg.get('num_wins_half_n_pre', 0)}/{total_cfgs} pre, {mean_agg.get('num_wins_half_n_post', 0)}/{total_cfgs} post; Min: {min_agg.get('num_wins_half_n_pre', 0)}/{total_cfgs} pre, {min_agg.get('num_wins_half_n_post', 0)}/{total_cfgs} post)*\n"
            f"- **Configs beating ALL analytical non-core baselines (`GATE_PACKED + n/2`, `DETACHED_GATE + n/2`, `TWO_PASS`, `LINEAR_TOPOLOGY`):**\n"
            f"  - **Mean:** **{mean_agg.get('num_beats_all_analytical', 0)}** pre-extraction (**{mean_agg.get('num_beats_all_analytical_post', 0)}** post-extraction)\n"
            f"  - **Min:** **{min_agg.get('num_beats_all_analytical', 0)}** pre-extraction (**{min_agg.get('num_beats_all_analytical_post', 0)}** post-extraction)\n"
        )

        core_ms = mech.get("core_method_summary", {})
        if core_ms:
            lines.append("\n### Core QFT Final Qubit-to-QPU Readout & Extra SWAP Layer Cost\n")
            lines.append(
                "| Method | Core Runs | Core Final Mirror Co-location | Cross-QPU SWAP Frac | Mean Extra SWAP E-bits | Min–Max Extra E-bits | Mean Extra / n |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for method in METHODS:
                cm = core_ms.get(method)
                if not cm:
                    continue
                lines.append(
                    f"| {method} | {cm['total_core_runs']} | "
                    f"{cm['mean_core_final_colocation_frac']:.2%} | "
                    f"{cm['mean_cross_qpu_swap_frac']:.2%} | "
                    f"{cm['mean_extra_swap_ebits']:.2f} | "
                    f"{cm['min_extra_swap_ebits']}–{cm['max_extra_swap_ebits']} | "
                    f"{cm['mean_extra_over_n']:.3f} |"
                )
            lines.append("")

        lines.append("\n### Per-Method Win & Mechanism Summary vs `core + extra SWAPs` (Exp 2 & Exp 3)\n")
        lines.append(
            "| Method | Configs | Mean Wins vs Core+extra (Pre / Post) | Min Wins vs Core+extra (Pre / Post) | Individual Run Wins (Pre / Post) | Mean SWAP Co-location | Mean Merged QFT+SWAP Hyperedges |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for method in METHODS:
            ms_run = mech.get("method_summary", {}).get(method, {})
            ms_mean = mean_agg.get("method_summary", {}).get(method, {})
            ms_min = min_agg.get("method_summary", {}).get(method, {})
            lines.append(
                f"| {method} | {ms_mean.get('total_configs', 0)} | "
                f"{ms_mean.get('wins_pre', 0)} / {ms_mean.get('wins_post', 0)} | "
                f"{ms_min.get('wins_pre', 0)} / {ms_min.get('wins_post', 0)} | "
                f"{ms_run.get('wins_pre', 0)} / {ms_run.get('wins_post', 0)} (of {ms_run.get('total_runs', 0)}) | "
                f"{ms_run.get('mean_swap_colocation_frac', 0):.2%} | "
                f"{ms_run.get('mean_merged_qft_swap_hyperedges', 0)} |"
            )
        lines.append("")

        # Union of configs beating all analytical baselines on mean or min
        mean_map = {
            (b["suite"], b["m"], b["n"], b["variant"], b["method"]): b
            for b in mean_agg.get("beats_all_analytical", [])
        }
        min_map = {
            (b["suite"], b["m"], b["n"], b["variant"], b["method"]): b
            for b in min_agg.get("beats_all_analytical", [])
        }
        summary_by_key = {
            (r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"]): r
            for r in summary_rows
        }
        all_ana_keys = sorted(
            set(mean_map.keys()) | set(min_map.keys()),
            key=lambda k: (0 if k[0] == "few_qpus" else 1, k[1], k[2], k[3], METHODS.index(k[4])),
        )
        if all_ana_keys:
            lines.append("\n### Configs Beating ALL Analytical Baselines (Mean and/or Min)\n")
            lines.append(
                "| Suite | m | n | Variant | Method | Mean Pre | Min Pre | Mean Post | Min Post | Best Analytical |"
            )
            lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|---:|")
            for k in all_ana_keys:
                sr = summary_by_key[k]
                best_ana = min(
                    int(sr["analytical_gate_packed_noncore"]),
                    int(sr["analytical_detached_gate_noncore"]),
                    int(sr["analytical_two_phase_lb"]),
                    int(sr["analytical_linear_topology"]),
                )
                lines.append(
                    f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | "
                    f"{_fmt_num(sr.get('cost_pre_mean', ''), is_mean=True)} | "
                    f"{_fmt_num(sr.get('cost_pre_min', ''), is_mean=False)} | "
                    f"{_fmt_num(sr.get('cost_post_mean', ''), is_mean=True)} | "
                    f"{_fmt_num(sr.get('cost_post_min', ''), is_mean=False)} | "
                    f"{best_ana} |"
                )
            lines.append("")

    if summary_rows:
        variants = [v for v, _, _ in _active_variants(summary_rows)]
        _append_scaling_table(
            lines,
            summary_rows,
            variants,
            stat="mean",
            heading=f"Experiment 2A — Full Cross-Transpiler Scaling Results (Average across {num_seeds} runs)",
        )
        if multi:
            _append_scaling_table(
                lines,
                summary_rows,
                variants,
                stat="min",
                heading=f"Experiment 2B — Full Cross-Transpiler Scaling Results (Minimum across {num_seeds} runs)",
            )

        core_rows = _read_csv(RESULTS_DIR / "exp2_core_baselines.csv")
        non_ok_core = [r for r in core_rows if r.get("extract_status", "ok") != "ok"]
        non_ok = [r for r in exp2_rows if r.get("extract_status", "ok") != "ok"]
        if non_ok or non_ok_core:
            lines.append("\n### Post-Extraction Timeouts & Upstream Errors\n")
            lines.append(
                "- `TO`: pytket-dqc `to_pytket_circuit(allow_update=True)` exceeded the 180s extraction timeout.\n"
                "- `ERR`: upstream `disqco` `PartitionedCircuitExtractor` raised `CircuitError('duplicate qubit arguments')` "
                "due to a bug in `disqco/circuit_extraction/DQC_qubit_manager.py:278-279` (`release_data_qubit` appends a "
                "communication qubit to `free_data[p]`); `cost_pre` and placement metadata are still preserved.\n"
                "- `PERR`: upstream `pytket_dqc_cpp` `VertexCover` raised `networkx.exception.NetworkXError: Graph is not bipartite.` "
                "at `pytket_dqc_cpp/packing/pacman.py:1180` (`Annealing` placement produced a non-bipartite conflict graph).\n"
            )
            lines.append("| Suite | m | n | Variant | Method | Seed | Status | Cost Pre |")
            lines.append("|---|---:|---:|---|---|---:|---|---:|")
            for r in non_ok_core:
                lines.append(
                    f"| {r['suite']} | {r['num_partitions']} | {r['num_qubits']} | `core` | "
                    f"{r['method']} | `{r['seed']}` | `{r['extract_status']}` | {r['core_pre'] or '-'} |"
                )
            for r in non_ok:
                lines.append(
                    f"| {r['suite']} | {r['num_partitions']} | {r['num_qubits']} | `{r['variant']}` | "
                    f"{r['method']} | `{r['seed']}` | `{r['extract_status']}` | {r['cost_pre'] or '-'} |"
                )
            lines.append("")

    report_path = BASE_DIR / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated plots in {PLOTS_DIR} and main report at {report_path}")


def generate_audits_report() -> None:
    """Generate audits/report.md strictly for audit experiments (Exp 0, 1, 4)."""
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = AUDITS_RESULTS_DIR / "exp0_audit.json"
    exp1_rows = _read_csv(AUDITS_RESULTS_DIR / "exp1_variants.csv")
    exp4_rows = _read_csv(AUDITS_RESULTS_DIR / "exp4_reproducibility.csv")

    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    lines: list[str] = []
    lines.append("# Non-Core QFT Transpiled Partitioning — Audits Report (Exp 0, 1, 4)\n")

    if audit:
        lines.append("## Experiment 0 — Transpiler Integrity & Pitfall Audit\n")
        exact_checks = audit.get("exact_checks", [])
        unitary_checks = audit.get("unitary_checks", [])
        lines.append(
            f"- **All exact invariants & unitary fidelity checks passed:** `{audit.get('all_exact_passed')}`\n"
            f"- **Exact invariant checks (`n=8..48`):** `{sum(1 for c in exact_checks if c.get('passed'))}/{len(exact_checks)}` passed\n"
            f"- **Unitary fidelity checks (`n=4,6,8`, tol `1e-11`):** `{sum(1 for c in unitary_checks if c.get('passed'))}/{len(unitary_checks)}` passed\n"
        )
        lines.append("\n### Naive Transpiler Pitfalls Observed\n")
        lines.append("| n | Pitfall | Expected 2q | Actual 2q | Impact |")
        lines.append("|---:|---|---:|---:|---|")
        for p in audit.get("pitfalls", []):
            if p["num_qubits"] in (8, 16, 24, 32, 40, 48):
                impact = (
                    f"Dropped/elided {p['dropped_or_elided_2q']} 2q gates"
                    if "dropped_or_elided_2q" in p
                    else f"Doubled +{p['doubled_extra_2q']} extra 2q gates"
                )
                lines.append(
                    f"| {p['num_qubits']} | `{p['pitfall']}` | {p['expected_2q']} | {p['actual_2q']} | {impact} |"
                )
        lines.append("")

    if exp1_rows:
        lines.append("\n## Experiment 1 — Transpiler & SWAP-Orientation Sensitivity (n=8..24, m=2,4)\n")
        by_variant = defaultdict(lambda: {"wins_pre": 0, "wins_post": 0, "sum_pre": 0, "sum_post": 0, "n": 0})
        by_cfg: dict[tuple[int, int, str], dict[str, tuple[str, str]]] = defaultdict(dict)
        for r in exp1_rows:
            v = r["variant"]
            by_cfg[(int(r["num_partitions"]), int(r["num_qubits"]), r["method"])][v] = (
                r["cost_pre"],
                r["cost_post"],
            )
            if r["cost_pre"] == "":
                continue
            by_variant[v]["n"] += 1
            by_variant[v]["sum_pre"] += int(r["cost_pre"])
            if r["cost_post"] != "":
                by_variant[v]["sum_post"] += int(r["cost_post"])
            if r["beats_core_pre"] == "True":
                by_variant[v]["wins_pre"] += 1
            if r["beats_core_post"] == "True":
                by_variant[v]["wins_post"] += 1

        opt3_diffs = sum(
            1
            for m_map in by_cfg.values()
            if "qiskit_opt1_fwd" in m_map
            and "qiskit_opt3_no_elide" in m_map
            and m_map["qiskit_opt1_fwd"] != m_map["qiskit_opt3_no_elide"]
        )
        lines.append(
            f"- **`qiskit_opt1_fwd` vs `qiskit_opt3_no_elide` cost differences:** `{opt3_diffs}/{len(by_cfg)}` configs.\n"
        )
        lines.append("\n| Variant | Runs | Wins Pre | Wins Post | Mean Cost Pre | Mean Cost Post |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for v in ("qiskit_opt1_fwd", "qiskit_opt1_rev", "qiskit_opt3_no_elide", "pytket_dqc_exact"):
            if v in by_variant:
                d = by_variant[v]
                lines.append(
                    f"| `{v}` | {d['n']} | {d['wins_pre']} | {d['wins_post']} | "
                    f"{d['sum_pre']/d['n']:.2f} | {d['sum_post']/d['n']:.2f} |"
                )
        lines.append("")

    if exp4_rows:
        lines.append("\n## Experiment 4 — Determinism & Multi-Seed Robustness\n")
        det1 = [r for r in exp4_rows if r["exp"] == "exp4_det_run1"]
        det2 = [r for r in exp4_rows if r["exp"] == "exp4_det_run2"]
        mismatches = sum(
            1
            for r1, r2 in zip(det1, det2)
            if r1["cost_pre"] != r2["cost_pre"]
            or r1["cost_post"] != r2["cost_post"]
            or r1["placement_final"] != r2["placement_final"]
        )
        lines.append(f"- **Determinism check ({len(det1)} pairs, PYTHONHASHSEED=56426435):** `{mismatches}` mismatches.\n")

        seed_rows = [r for r in exp4_rows if r["exp"].startswith("exp4_seed_")]
        by_seed = defaultdict(lambda: {"wins_pre": 0, "wins_post": 0, "n": 0})
        by_method_seed = defaultdict(lambda: {"wins_pre": 0, "wins_post": 0, "n": 0})
        for r in seed_rows:
            if r["cost_pre"] == "":
                continue
            s = r["seed"]
            by_seed[s]["n"] += 1
            by_method_seed[(s, r["method"])]["n"] += 1
            if r["beats_core_pre"] == "True":
                by_seed[s]["wins_pre"] += 1
                by_method_seed[(s, r["method"])]["wins_pre"] += 1
            if r["beats_core_post"] == "True":
                by_seed[s]["wins_post"] += 1
                by_method_seed[(s, r["method"])]["wins_post"] += 1
        lines.append("\n### Aggregate Wins by Seed (`n=8..24`)\n")
        lines.append("| Seed (`PYTHONHASHSEED` & Transpiler/Partitioner) | Runs | Wins Pre vs Core+n/2 | Wins Post vs Core+n/2 |")
        lines.append("|---:|---:|---:|---:|")
        for s in sorted(by_seed.keys(), key=int):
            d = by_seed[s]
            lines.append(f"| `{s}` | {d['n']} | {d['wins_pre']} | {d['wins_post']} |")
        lines.append("")

        lines.append("\n### Per-Method Wins by Seed (`14` runs per seed/method)\n")
        lines.append("| Method | Seed `123456` (pre/post) | Seed `987654` (pre/post) | Seed `56426435` (pre/post) |")
        lines.append("|---|---|---|---|")
        for method in METHODS:
            cells = []
            for s in ("123456", "987654", "56426435"):
                d = by_method_seed[(s, method)]
                cells.append(f"{d['wins_pre']}/{d['wins_post']}")
            lines.append(f"| {method} | {cells[0]} | {cells[1]} | {cells[2]} |")
        lines.append("")

    report_path = AUDITS_DIR / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated audits report at {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate non-core QFT plots and reports.")
    parser.add_argument(
        "--target",
        choices=["main", "audits", "all"],
        default="all",
        help="Which report suite to generate.",
    )
    args = parser.parse_args()
    if args.target in ("main", "all"):
        generate_main_report()
    if args.target in ("audits", "all"):
        generate_audits_report()


if __name__ == "__main__":
    main()
