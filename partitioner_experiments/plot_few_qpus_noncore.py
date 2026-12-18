import ast
from math import floor
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def _add_swap_ebits(count, num_qubits):
    """Non-core QFT: add the floor(n/2) end-of-circuit teleportation e-bits."""
    return count + floor(num_qubits / 2)


def _extra_swap_ebits_from_layout(final_layout, num_qubits):
    """Compute +2 e-bits per mirror SWAP pair (i, n-1-i) on different QPUs."""
    cross_qpu_swaps = sum(
        1
        for i in range(num_qubits // 2)
        if final_layout[i] != final_layout[num_qubits - 1 - i]
    )
    return 2 * cross_qpu_swaps


def _parse_int_or_none(value_str: str):
    value_str = value_str.strip()
    if value_str == "None":
        return None
    return int(value_str)


def _parse_results_file(filepath: Path) -> list[dict]:
    records = []
    cur = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("qpu_size="):
                if cur:
                    records.append(cur)
                parts = {k.strip(): int(v.strip()) for k, v in (p.split("=") for p in line.split(","))}
                cur = {
                    "qpu_size": parts["qpu_size"],
                    "num_qubits": parts["num_qubits"],
                    "num_partitions": parts["num_partitions"],
                    "seed": parts.get("seed"),
                    "final_layout": None,
                }
            elif line.startswith("Min e-bit count:"):
                cur["pre"] = _parse_int_or_none(line.split(":", 1)[1])
            elif line.startswith("Post-extraction e-bit count:"):
                cur["post"] = _parse_int_or_none(line.split(":", 1)[1])
            elif line.startswith("Time taken for"):
                cur["time"] = float(line.split(":", 1)[1].split()[0].strip())
            elif line.startswith("Time_fixing taken for"):
                cur["time_fixing"] = float(line.split(":", 1)[1].split()[0].strip())
            elif line.startswith("Final layout:"):
                layout_str = line.split(":", 1)[1].strip()
                cur["final_layout"] = None if layout_str == "None" else ast.literal_eval(layout_str)
    if cur:
        records.append(cur)
    return records


def _agg_median_minmax(values: list[float]) -> tuple[float, float, float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return np.nan, np.nan, np.nan
    return float(np.median(valid)), float(np.min(valid)), float(np.max(valid))


def _fmt_num(val: float) -> str:
    if np.isnan(val):
        return ""
    if abs(val - round(val)) < 1e-9:
        return str(round(val))
    return f"{val:.1f}"


def _draw_whiskers(x_pos, centers, mins, maxs):
    for xp, c, lo, hi in zip(x_pos, centers, mins, maxs):
        if np.isnan(c) or np.isnan(lo) or np.isnan(hi) or hi <= lo:
            continue
        yerr_low = max(0.0, c - lo)
        yerr_high = max(0.0, hi - c)
        plt.errorbar(
            [xp],
            [c],
            yerr=[[yerr_low], [yerr_high]],
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=2.5,
            zorder=5,
        )


def _summarize_records(records: list[dict], group_key: str, mode: str) -> tuple[list[int], list[dict], list[dict]]:
    grouped = {}
    for rec in records:
        grouped.setdefault(rec[group_key], []).append(rec)

    keys = []
    e_stats = []
    t_stats = []
    for k, group in grouped.items():
        keys.append(k)
        pre_vals = []
        post_vals = []
        for r in group:
            pre = r.get("pre")
            post = r.get("post")
            if mode == "core_swap":
                layout = r.get("final_layout")
                if layout is not None:
                    extra = _extra_swap_ebits_from_layout(layout, r["num_qubits"])
                    if pre is not None:
                        pre = pre + extra
                    if post is not None:
                        post = post + extra
                else:
                    pre, post = None, None
            elif mode == "core_half_n":
                if pre is not None:
                    pre = _add_swap_ebits(pre, r["num_qubits"])
                if post is not None:
                    post = _add_swap_ebits(post, r["num_qubits"])
            pre_vals.append(pre)
            post_vals.append(post)

        pre_med, pre_min, pre_max = _agg_median_minmax(pre_vals)
        post_med, post_min, post_max = _agg_median_minmax(post_vals)
        e_stats.append({
            "pre_med": pre_med, "pre_min": pre_min, "pre_max": pre_max,
            "post_med": post_med, "post_min": post_min, "post_max": post_max,
        })

        t_med, t_min, t_max = _agg_median_minmax([r.get("time") for r in group])
        tot_med, tot_min, tot_max = _agg_median_minmax(
            [r["time"] + r["time_fixing"] for r in group if r.get("time") is not None and r.get("time_fixing") is not None]
        )
        t_stats.append({
            "t_med": t_med, "t_min": t_min, "t_max": t_max,
            "tot_med": tot_med, "tot_min": tot_min, "tot_max": tot_max,
        })
    return keys, e_stats, t_stats


def _plot_ebit_series(x, offset, width, stats, color, y_max_ebit, hatched=False, label=None):
    pre_med = [s["pre_med"] for s in stats]
    pre_min = [s["pre_min"] for s in stats]
    pre_max = [s["pre_max"] for s in stats]
    post_med = [s["post_med"] for s in stats]
    post_min = [s["post_min"] for s in stats]
    post_max = [s["post_max"] for s in stats]
    added_med = [max(0.0, post - pre) for pre, post in zip(pre_med, post_med)]
    top_med = [pre + add for pre, add in zip(pre_med, added_med)]

    pre_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(pre_med, pre_min)]
    pre_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(pre_med, pre_max)]
    low_kwargs = dict(
        color=color,
        alpha=0.75 if hatched else 1.0,
        yerr=[pre_yerr_low, pre_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        low_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    if label is not None:
        low_kwargs["label"] = label
    rects_low = plt.bar(x + offset, pre_med, width, **low_kwargs)
    lower_labels = [
        _fmt_num(pre) if add >= max(2.0, 0.04 * y_max_ebit) else ""
        for pre, add in zip(pre_med, added_med)
    ]
    plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=7)

    top_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(top_med, post_min)]
    top_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(top_med, post_max)]
    top_kwargs = dict(
        bottom=pre_med,
        color=color,
        alpha=0.35 if hatched else 0.45,
        yerr=[top_yerr_low, top_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        top_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    rects_top = plt.bar(x + offset, added_med, width, **top_kwargs)
    upper_labels = [_fmt_num(top) for top in top_med]
    plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=7)

    _draw_whiskers(x + offset, top_med, post_min, post_max)
    pre_whisker_min = [lo if add > 0 else np.nan for lo, add in zip(pre_min, added_med)]
    pre_whisker_max = [hi if add > 0 else np.nan for hi, add in zip(pre_max, added_med)]
    _draw_whiskers(x + offset, pre_med, pre_whisker_min, pre_whisker_max)


def _plot_time_series(x, offset, width, stats, color, t_max_overall, formatter, hatched=False, label=None):
    t_med = [s["t_med"] for s in stats]
    t_min = [s["t_min"] for s in stats]
    t_max = [s["t_max"] for s in stats]
    tot_med = [s["tot_med"] for s in stats]
    tot_min = [s["tot_min"] for s in stats]
    tot_max = [s["tot_max"] for s in stats]
    added_med = [max(0.0, tot - t) for t, tot in zip(t_med, tot_med)]
    top_med = [t + add for t, add in zip(t_med, added_med)]

    t_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(t_med, t_min)]
    t_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(t_med, t_max)]
    low_kwargs = dict(
        color=color,
        alpha=0.75 if hatched else 1.0,
        yerr=[t_yerr_low, t_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        low_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    if label is not None:
        low_kwargs["label"] = label
    rects_low = plt.bar(x + offset, t_med, width, **low_kwargs)
    lower_labels = [
        formatter(t) if add >= max(2.0, 0.04 * t_max_overall) else ""
        for t, add in zip(t_med, added_med)
    ]
    plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=7)

    tot_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(top_med, tot_min)]
    tot_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(top_med, tot_max)]
    top_kwargs = dict(
        bottom=t_med,
        color=color,
        alpha=0.35 if hatched else 0.45,
        yerr=[tot_yerr_low, tot_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        top_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    rects_top = plt.bar(x + offset, added_med, width, **top_kwargs)
    upper_labels = [formatter(top) for top in top_med]
    plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=7)

    _draw_whiskers(x + offset, top_med, tot_min, tot_max)
    t_whisker_min = [lo if add > 0 else np.nan for lo, add in zip(t_min, added_med)]
    t_whisker_max = [hi if add > 0 else np.nan for hi, add in zip(t_max, added_med)]
    _draw_whiskers(x + offset, t_med, t_whisker_min, t_whisker_max)


def plot_results():
    # Define file paths
    partitioner_filenames = [
        "results-data-gcp-s.txt",
        "results-data-gcp-e.txt",
        "results-data-fgp-roee.txt",
        "results-data-pytket-aesd.txt",
        "results-data-pytket-pe.txt",
        "results-data-pytket-phe.txt",
        "results-data-mlfm-r.txt",
    ]
    partitioner_method_names = [
        "GCP-S",
        "GCP-E",
        "FGP-rOEE",
        "Pytket-AESD",
        "Pytket-PE",
        "Pytket-PHE",
        "MLFM-R",
    ]
    core_analytical_filenames = [
        "results-data-gate-packed.txt",
        "results-data-gate-detached.txt",
    ]
    core_analytical_names = [
        "Packed Gates (Ours)",
        "Detached Gates (Ours)",
    ]
    noncore_analytical_filenames = [
        "results-data-linear-topology.txt",
        "results-data-two-phase.txt",
    ]
    noncore_analytical_names = [
        "Linear Topology",
        "Two-pass",
    ]
    analytical_method_names = core_analytical_names + noncore_analytical_names
    colors = [*plt.cm.tab10.colors, "teal"]

    for num_partitions in [2, 4]:
        read_folderpath = Path(__file__).resolve().parent / f'results_few_qpus/{num_partitions}_qpus/'
        write_folderpath = Path(__file__).resolve().parent / f'results_few_qpus_noncore/{num_partitions}_qpus/'
        write_folderpath.mkdir(parents=True, exist_ok=True)

        qubit_counts_ref = None
        core_swap_e_stats = {}
        core_time_stats = {}
        transpiled_e_stats = {}
        transpiled_time_stats = {}
        analytical_e_stats = {}
        analytical_time_stats = {}

        for filename, method_name in zip(partitioner_filenames, partitioner_method_names):
            ks, es, ts = _summarize_records(_parse_results_file(read_folderpath / filename), "num_qubits", "core_swap")
            if qubit_counts_ref is None:
                qubit_counts_ref = ks
            assert ks == qubit_counts_ref, f"Qubit counts mismatch for core {method_name}"
            core_swap_e_stats[method_name] = es
            core_time_stats[method_name] = ts

            ks_nc, es_nc, ts_nc = _summarize_records(_parse_results_file(write_folderpath / filename), "num_qubits", "direct")
            assert ks_nc == qubit_counts_ref, f"Qubit counts mismatch for non-core {method_name}"
            transpiled_e_stats[method_name] = es_nc
            transpiled_time_stats[method_name] = ts_nc

        for filename, method_name in zip(core_analytical_filenames, core_analytical_names):
            ks, es, ts = _summarize_records(_parse_results_file(read_folderpath / filename), "num_qubits", "core_half_n")
            assert ks == qubit_counts_ref, f"Qubit counts mismatch for {method_name}"
            analytical_e_stats[method_name] = es
            analytical_time_stats[method_name] = ts

        for filename, method_name in zip(noncore_analytical_filenames, noncore_analytical_names):
            ks, es, ts = _summarize_records(_parse_results_file(write_folderpath / filename), "num_qubits", "direct")
            assert ks == qubit_counts_ref, f"Qubit counts mismatch for {method_name}"
            analytical_e_stats[method_name] = es
            analytical_time_stats[method_name] = ts

        qubit_counts = qubit_counts_ref
        x = np.arange(len(qubit_counts))

        # Plotting: 2 paired bars per partitioner (Core+SWAP hatched, Transpiled solid) + 4 analytical bars
        num_bars = 2 * len(partitioner_method_names) + len(analytical_method_names)
        width = 1 / (num_bars + 1.5)
        figsize = (len(qubit_counts) * (num_bars + 1.5) * 0.32, 5.5)

        all_ebit_stats = (
            list(core_swap_e_stats.values())
            + list(transpiled_e_stats.values())
            + list(analytical_e_stats.values())
        )
        y_max_ebit = max(
            (s["post_max"] for stats in all_ebit_stats for s in stats if not np.isnan(s["post_max"])),
            default=1.0,
        )

        plt.figure(figsize=figsize)
        slot = 0
        for i, method in enumerate(partitioner_method_names):
            color = colors[i]
            _plot_ebit_series(x, width * slot, width, core_swap_e_stats[method], color, y_max_ebit, hatched=True, label=None)
            slot += 1
            _plot_ebit_series(x, width * slot, width, transpiled_e_stats[method], color, y_max_ebit, hatched=False, label=method)
            slot += 1

        for j, method in enumerate(analytical_method_names):
            color = colors[len(partitioner_method_names) + j]
            _plot_ebit_series(x, width * slot, width, analytical_e_stats[method], color, y_max_ebit, hatched=False, label=method)
            slot += 1

        plt.xlabel("Number of Qubits")
        plt.ylabel("E-bit Count")
        plt.title(f"Non-core E-bit Count (median with min/max: Core+SWAP vs. Transpiled) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x + width * (num_bars - 1) / 2, qubit_counts)
        plt.margins(y=0.12)
        handles, labels = plt.gca().get_legend_handles_labels()
        handles += [
            Patch(facecolor="lightgray", hatch="///", edgecolor="black", label="Core + SWAP (final layout)"),
            Patch(facecolor="lightgray", edgecolor="none", label="Transpiled / Analytical"),
        ]
        plt.legend(handles=handles, loc='upper left')
        plt.savefig(write_folderpath / "bar_chart_e_bit_count_vs_num_qubits.png", bbox_inches="tight")
        plt.close()

        # Plot time vs num_qubits
        all_time_stats = (
            list(core_time_stats.values())
            + list(transpiled_time_stats.values())
            + list(analytical_time_stats.values())
        )
        t_max_overall = max(
            (s["tot_max"] for stats in all_time_stats for s in stats if not np.isnan(s["tot_max"])),
            default=1.0,
        )

        def formatter(f: float):
            if np.isnan(f):
                return ""
            if f == 0:
                return "0"
            elif f < 1:
                return "~0"
            else:
                return str(round(f))

        plt.figure(figsize=figsize)
        slot = 0
        for i, method in enumerate(partitioner_method_names):
            color = colors[i]
            _plot_time_series(x, width * slot, width, core_time_stats[method], color, t_max_overall, formatter, hatched=True, label=None)
            slot += 1
            _plot_time_series(x, width * slot, width, transpiled_time_stats[method], color, t_max_overall, formatter, hatched=False, label=method)
            slot += 1

        for j, method in enumerate(analytical_method_names):
            color = colors[len(partitioner_method_names) + j]
            _plot_time_series(x, width * slot, width, analytical_time_stats[method], color, t_max_overall, formatter, hatched=False, label=method)
            slot += 1

        plt.xlabel("Number of Qubits")
        plt.ylabel("Time (seconds)")
        plt.title(f"Time (median with min/max: Core vs. Transpiled) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x + width * (num_bars - 1) / 2, qubit_counts)
        plt.margins(y=0.12)
        handles, labels = plt.gca().get_legend_handles_labels()
        handles += [
            Patch(facecolor="lightgray", hatch="///", edgecolor="black", label="Core"),
            Patch(facecolor="lightgray", edgecolor="none", label="Transpiled / Analytical"),
        ]
        plt.legend(handles=handles, loc='upper left')
        plt.savefig(write_folderpath / "bar_chart_time_vs_num_qubits.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    plot_results()
