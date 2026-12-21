import ast
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def _add_swap_ebits(ebit_count, num_qubits, num_partitions):
    """Non-core QFT: add +2 e-bits per cross-QPU mirror SWAP pair for equal-sized QPUs."""
    qpu_size = num_qubits // num_partitions
    local_swaps = (qpu_size // 2) if (num_partitions % 2 == 1) else 0
    cross_qpu_swaps = (num_qubits // 2) - local_swaps
    return ebit_count + 2 * cross_qpu_swaps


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
    current_record = {}
    with open(filepath, "r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("qpu_size="):
                if current_record:
                    records.append(current_record)
                parts = {
                    key.strip(): int(value.strip())
                    for key, value in (part.split("=") for part in line.split(","))
                }
                current_record = {
                    "qpu_size": parts["qpu_size"],
                    "num_qubits": parts["num_qubits"],
                    "num_partitions": parts["num_partitions"],
                    "seed": parts.get("seed"),
                    "final_layout": None,
                }
            elif line.startswith("Min e-bit count:"):
                current_record["pre"] = _parse_int_or_none(line.split(":", 1)[1])
            elif line.startswith("Post-extraction e-bit count:"):
                current_record["post"] = _parse_int_or_none(line.split(":", 1)[1])
            elif line.startswith("Time taken for"):
                current_record["time"] = float(line.split(":", 1)[1].split()[0].strip())
            elif line.startswith("Time_fixing taken for"):
                current_record["time_fixing"] = float(line.split(":", 1)[1].split()[0].strip())
            elif line.startswith("Final layout:"):
                layout_str = line.split(":", 1)[1].strip()
                current_record["final_layout"] = None if layout_str == "None" else ast.literal_eval(layout_str)
    if current_record:
        records.append(current_record)
    return records


def _agg_median_minmax(values: list[float]) -> tuple[float, float, float]:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return np.nan, np.nan, np.nan
    return float(np.median(valid)), float(np.min(valid)), float(np.max(valid))


def _fmt_num(val: float) -> str:
    if np.isnan(val):
        return ""
    if abs(val - round(val)) < 1e-9:
        return str(round(val))
    return f"{val:.1f}"


def _draw_whiskers(x_positions, centers, mins, maxs):
    for x_coord, center, low, high in zip(x_positions, centers, mins, maxs):
        if np.isnan(center) or np.isnan(low) or np.isnan(high) or high <= low:
            continue
        yerr_low = max(0.0, center - low)
        yerr_high = max(0.0, high - center)
        plt.errorbar(
            [x_coord],
            [center],
            yerr=[[yerr_low], [yerr_high]],
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=2.5,
            zorder=5,
        )


def _summarize_records(records: list[dict], group_key: str, mode: str) -> tuple[list[int], list[dict], list[dict]]:
    grouped = {}
    for record in records:
        grouped.setdefault(record[group_key], []).append(record)

    keys = []
    e_stats = []
    t_stats = []
    for group_value, group in grouped.items():
        keys.append(group_value)
        pre_vals = []
        post_vals = []
        for record in group:
            pre = record.get("pre")
            post = record.get("post")
            if mode == "core_swap":
                layout = record.get("final_layout")
                if layout is not None:
                    extra = _extra_swap_ebits_from_layout(layout, record["num_qubits"])
                    if pre is not None:
                        pre = pre + extra
                    if post is not None:
                        post = post + extra
                else:
                    pre, post = None, None
            elif mode == "core_equal_swap":
                if pre is not None:
                    pre = _add_swap_ebits(pre, record["num_qubits"], record["num_partitions"])
                if post is not None:
                    post = _add_swap_ebits(post, record["num_qubits"], record["num_partitions"])
            pre_vals.append(pre)
            post_vals.append(post)

        pre_med, pre_min, pre_max = _agg_median_minmax(pre_vals)
        post_med, post_min, post_max = _agg_median_minmax(post_vals)
        e_stats.append({
            "pre_med": pre_med, "pre_min": pre_min, "pre_max": pre_max,
            "post_med": post_med, "post_min": post_min, "post_max": post_max,
        })

        time_med, time_min, time_max = _agg_median_minmax(
            [record.get("time") for record in group if record.get("pre") is not None]
        )
        total_time_med, total_time_min, total_time_max = _agg_median_minmax(
            [
                record["time"] + record["time_fixing"]
                for record in group
                if record.get("pre") is not None
                and record.get("post") is not None
                and record.get("time") is not None
                and record.get("time_fixing") is not None
            ]
        )
        t_stats.append({
            "t_med": time_med, "t_min": time_min, "t_max": time_max,
            "tot_med": total_time_med, "tot_min": total_time_min, "tot_max": total_time_max,
        })
    return keys, e_stats, t_stats


def _plot_ebit_series(x_positions, offset, width, stats, color, y_max_ebit, hatched=False, label=None):
    pre_med = [stat["pre_med"] for stat in stats]
    pre_min = [stat["pre_min"] for stat in stats]
    pre_max = [stat["pre_max"] for stat in stats]
    post_med = [stat["post_med"] for stat in stats]
    post_min = [stat["post_min"] for stat in stats]
    post_max = [stat["post_max"] for stat in stats]
    added_med = [max(0.0, post - pre) for pre, post in zip(pre_med, post_med)]
    top_med = [pre + added for pre, added in zip(pre_med, added_med)]

    pre_yerr_low = [
        max(0.0, center - low) if not np.isnan(center) else 0.0
        for center, low in zip(pre_med, pre_min)
    ]
    pre_yerr_high = [
        max(0.0, high - center) if not np.isnan(center) else 0.0
        for center, high in zip(pre_med, pre_max)
    ]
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
    rects_low = plt.bar(x_positions + offset, pre_med, width, **low_kwargs)
    lower_labels = [
        _fmt_num(pre) if added >= max(2.0, 0.04 * y_max_ebit) else ""
        for pre, added in zip(pre_med, added_med)
    ]
    plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=7)

    top_yerr_low = [
        max(0.0, center - low) if not np.isnan(center) else 0.0
        for center, low in zip(top_med, post_min)
    ]
    top_yerr_high = [
        max(0.0, high - center) if not np.isnan(center) else 0.0
        for center, high in zip(top_med, post_max)
    ]
    top_kwargs = dict(
        bottom=pre_med,
        color=color,
        alpha=0.35 if hatched else 0.45,
        yerr=[top_yerr_low, top_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        top_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    rects_top = plt.bar(x_positions + offset, added_med, width, **top_kwargs)
    upper_labels = [_fmt_num(top) for top in top_med]
    plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=7)

    _draw_whiskers(x_positions + offset, top_med, post_min, post_max)
    pre_whisker_min = [low if added > 0 else np.nan for low, added in zip(pre_min, added_med)]
    pre_whisker_max = [high if added > 0 else np.nan for high, added in zip(pre_max, added_med)]
    _draw_whiskers(x_positions + offset, pre_med, pre_whisker_min, pre_whisker_max)


def _plot_time_series(x_positions, offset, width, stats, color, time_max_overall, formatter, hatched=False, label=None):
    time_med = [stat["t_med"] for stat in stats]
    time_min = [stat["t_min"] for stat in stats]
    time_max = [stat["t_max"] for stat in stats]
    total_time_med = [stat["tot_med"] for stat in stats]
    total_time_min = [stat["tot_min"] for stat in stats]
    total_time_max = [stat["tot_max"] for stat in stats]
    added_med = [max(0.0, total - time_val) for time_val, total in zip(time_med, total_time_med)]
    top_med = [time_val + added for time_val, added in zip(time_med, added_med)]

    time_yerr_low = [
        max(0.0, center - low) if not np.isnan(center) else 0.0
        for center, low in zip(time_med, time_min)
    ]
    time_yerr_high = [
        max(0.0, high - center) if not np.isnan(center) else 0.0
        for center, high in zip(time_med, time_max)
    ]
    low_kwargs = dict(
        color=color,
        alpha=0.75 if hatched else 1.0,
        yerr=[time_yerr_low, time_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        low_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    if label is not None:
        low_kwargs["label"] = label
    rects_low = plt.bar(x_positions + offset, time_med, width, **low_kwargs)
    lower_labels = [
        formatter(time_val) if added >= max(2.0, 0.04 * time_max_overall) else ""
        for time_val, added in zip(time_med, added_med)
    ]
    plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=7)

    total_yerr_low = [
        max(0.0, center - low) if not np.isnan(center) else 0.0
        for center, low in zip(top_med, total_time_min)
    ]
    total_yerr_high = [
        max(0.0, high - center) if not np.isnan(center) else 0.0
        for center, high in zip(top_med, total_time_max)
    ]
    top_kwargs = dict(
        bottom=time_med,
        color=color,
        alpha=0.35 if hatched else 0.45,
        yerr=[total_yerr_low, total_yerr_high],
        error_kw={"elinewidth": 0, "ecolor": "none"},
    )
    if hatched:
        top_kwargs.update(hatch="///", edgecolor="black", linewidth=0.5)
    rects_top = plt.bar(x_positions + offset, added_med, width, **top_kwargs)
    upper_labels = [formatter(top) for top in top_med]
    plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=7)

    _draw_whiskers(x_positions + offset, top_med, total_time_min, total_time_max)
    time_whisker_min = [low if added > 0 else np.nan for low, added in zip(time_min, added_med)]
    time_whisker_max = [high if added > 0 else np.nan for high, added in zip(time_max, added_med)]
    _draw_whiskers(x_positions + offset, time_med, time_whisker_min, time_whisker_max)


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
        "Detached Gates (Ours, unbounded)",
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
            keys, e_stats, t_stats = _summarize_records(_parse_results_file(read_folderpath / filename), "num_qubits", "core_swap")
            if qubit_counts_ref is None:
                qubit_counts_ref = keys
            assert keys == qubit_counts_ref, f"Qubit counts mismatch for core {method_name}"
            core_swap_e_stats[method_name] = e_stats
            core_time_stats[method_name] = t_stats

            keys_noncore, e_stats_noncore, t_stats_noncore = _summarize_records(_parse_results_file(write_folderpath / filename), "num_qubits", "direct")
            assert keys_noncore == qubit_counts_ref, f"Qubit counts mismatch for non-core {method_name}"
            transpiled_e_stats[method_name] = e_stats_noncore
            transpiled_time_stats[method_name] = t_stats_noncore

        for filename, method_name in zip(core_analytical_filenames, core_analytical_names):
            keys, e_stats, t_stats = _summarize_records(_parse_results_file(read_folderpath / filename), "num_qubits", "core_equal_swap")
            assert keys == qubit_counts_ref, f"Qubit counts mismatch for {method_name}"
            analytical_e_stats[method_name] = e_stats
            analytical_time_stats[method_name] = t_stats

        for filename, method_name in zip(noncore_analytical_filenames, noncore_analytical_names):
            keys, e_stats, t_stats = _summarize_records(_parse_results_file(write_folderpath / filename), "num_qubits", "direct")
            assert keys == qubit_counts_ref, f"Qubit counts mismatch for {method_name}"
            analytical_e_stats[method_name] = e_stats
            analytical_time_stats[method_name] = t_stats

        qubit_counts = qubit_counts_ref
        x_positions = np.arange(len(qubit_counts))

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
            (stat["post_max"] for stats in all_ebit_stats for stat in stats if not np.isnan(stat["post_max"])),
            default=1.0,
        )

        plt.figure(figsize=figsize)
        slot = 0
        for method_idx, method in enumerate(partitioner_method_names):
            color = colors[method_idx]
            _plot_ebit_series(x_positions, width * slot, width, core_swap_e_stats[method], color, y_max_ebit, hatched=True, label=None)
            slot += 1
            _plot_ebit_series(x_positions, width * slot, width, transpiled_e_stats[method], color, y_max_ebit, hatched=False, label=method)
            slot += 1

        for analytical_idx, method in enumerate(analytical_method_names):
            color = colors[len(partitioner_method_names) + analytical_idx]
            is_core_analytical = method in core_analytical_names
            _plot_ebit_series(x_positions, width * slot, width, analytical_e_stats[method], color, y_max_ebit, hatched=is_core_analytical, label=method)
            slot += 1

        plt.xlabel("Number of Qubits")
        plt.ylabel("E-bit Count")
        plt.title(f"Full QFT E-bit Count vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x_positions + width * (num_bars - 1) / 2, qubit_counts)
        plt.margins(y=0.12)
        handles, labels = plt.gca().get_legend_handles_labels()
        handles += [
            Patch(facecolor="lightgray", hatch="///", edgecolor="black", label="Core + SWAPs"),
            Patch(facecolor="lightgray", edgecolor="none", label="Native Full QFT"),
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
        time_max_overall = max(
            (stat["tot_max"] for stats in all_time_stats for stat in stats if not np.isnan(stat["tot_max"])),
            default=1.0,
        )

        def formatter(value: float):
            if np.isnan(value):
                return ""
            if value == 0:
                return "0"
            elif value < 1:
                return "~0"
            else:
                return str(round(value))

        plt.figure(figsize=figsize)
        slot = 0
        for method_idx, method in enumerate(partitioner_method_names):
            color = colors[method_idx]
            _plot_time_series(x_positions, width * slot, width, core_time_stats[method], color, time_max_overall, formatter, hatched=True, label=None)
            slot += 1
            _plot_time_series(x_positions, width * slot, width, transpiled_time_stats[method], color, time_max_overall, formatter, hatched=False, label=method)
            slot += 1

        for analytical_idx, method in enumerate(analytical_method_names):
            color = colors[len(partitioner_method_names) + analytical_idx]
            is_core_analytical = method in core_analytical_names
            _plot_time_series(x_positions, width * slot, width, analytical_time_stats[method], color, time_max_overall, formatter, hatched=is_core_analytical, label=method)
            slot += 1

        plt.xlabel("Number of Qubits")
        plt.ylabel("Time (seconds)")
        plt.title(f"Full QFT Circuit Partitioning Runtime vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x_positions + width * (num_bars - 1) / 2, qubit_counts)
        plt.margins(y=0.12)
        handles, labels = plt.gca().get_legend_handles_labels()
        handles += [
            Patch(facecolor="lightgray", hatch="///", edgecolor="black", label="Core + SWAPs"),
            Patch(facecolor="lightgray", edgecolor="none", label="Native Full QFT"),
        ]
        plt.legend(handles=handles, loc='upper left')
        plt.savefig(write_folderpath / "bar_chart_time_vs_num_qubits.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    plot_results()
