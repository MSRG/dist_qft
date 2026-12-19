import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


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


def plot_results():
    # Define file paths
    result_filenames = [
        "results-data-gcp-s.txt",
        "results-data-gcp-e.txt",
        "results-data-fgp-roee.txt",
        "results-data-pytket-aesd.txt",
        "results-data-pytket-pe.txt",
        "results-data-pytket-phe.txt",
        "results-data-mlfm-r.txt",
        "results-data-gate-packed.txt",
        "results-data-gate-detached.txt",
    ]
    method_names = [
        "GCP-S",
        "GCP-E",
        "FGP-rOEE",
        "Pytket-AESD",
        "Pytket-PE",
        "Pytket-PHE",
        "MLFM-R",
        "Packed Gates (Ours)",
        "Detached Gates (Ours)",
    ]

    for num_partitions in [2, 4]:
        folderpath = Path(__file__).resolve().parent / f'results_few_qpus/{num_partitions}_qpus/'

        # Initialize data storage
        qubit_counts = {method: [] for method in method_names}
        e_bit_stats = {method: [] for method in method_names}
        time_stats = {method: [] for method in method_names}

        for filename, method_name in zip(result_filenames, method_names):
            filepath = folderpath / filename
            records = _parse_results_file(filepath)

            grouped = {}
            for rec in records:
                grouped.setdefault(rec["num_qubits"], []).append(rec)

            for num_qubits, group in grouped.items():
                qubit_counts[method_name].append(num_qubits)
                pre_med, pre_min, pre_max = _agg_median_minmax([record.get("pre") for record in group])
                post_med, post_min, post_max = _agg_median_minmax([record.get("post") for record in group])
                e_bit_stats[method_name].append({
                    "pre_med": pre_med, "pre_min": pre_min, "pre_max": pre_max,
                    "post_med": post_med, "post_min": post_min, "post_max": post_max,
                })

                time_med, time_min, time_max = _agg_median_minmax([record.get("time") for record in group])
                total_time_med, total_time_min, total_time_max = _agg_median_minmax(
                    [
                        record["time"] + record["time_fixing"]
                        for record in group
                        if record.get("time") is not None and record.get("time_fixing") is not None
                    ]
                )
                time_stats[method_name].append({
                    "t_med": time_med, "t_min": time_min, "t_max": time_max,
                    "tot_med": total_time_med, "tot_min": total_time_min, "tot_max": total_time_max,
                })

        for method_idx in range(len(method_names) - 1):
            assert qubit_counts[method_names[method_idx]] == qubit_counts[method_names[method_idx + 1]], (
                f"Qubit counts do not match across methods {method_names[method_idx]} and {method_names[method_idx + 1]}"
            )
        qubit_counts = qubit_counts[method_names[0]]
        x_positions = np.arange(len(qubit_counts))

        # Plotting
        width = 1 / (len(method_names) + 1)  # the width of the bars
        figsize = (width * len(qubit_counts) * 30, 5)

        y_max_ebit = max(
            (stat["post_max"] for stats in e_bit_stats.values() for stat in stats if not np.isnan(stat["post_max"])),
            default=1.0,
        )

        # Plot e-bit count vs num_qubits, stacked like the times: the bottom
        # segment is the pre-extraction median cost and the upper segment is the
        # e-bits added by circuit extraction, with (min, max) whiskers across seeds.
        plt.figure(figsize=figsize)
        for method_idx, method in enumerate(method_names):
            stats = e_bit_stats[method]
            offset = width * method_idx
            color = plt.cm.tab10(method_idx % 10)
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
            rects_low = plt.bar(
                x_positions + offset,
                pre_med,
                width,
                label=method,
                color=color,
                yerr=[pre_yerr_low, pre_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            lower_labels = [
                _fmt_num(pre) if added >= max(2.0, 0.04 * y_max_ebit) else ""
                for pre, added in zip(pre_med, added_med)
            ]
            plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=8)

            top_yerr_low = [
                max(0.0, center - low) if not np.isnan(center) else 0.0
                for center, low in zip(top_med, post_min)
            ]
            top_yerr_high = [
                max(0.0, high - center) if not np.isnan(center) else 0.0
                for center, high in zip(top_med, post_max)
            ]
            rects_top = plt.bar(
                x_positions + offset,
                added_med,
                width,
                bottom=pre_med,
                color=color,
                alpha=0.45,
                yerr=[top_yerr_low, top_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            upper_labels = [_fmt_num(top) for top in top_med]
            plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=8)

            _draw_whiskers(x_positions + offset, top_med, post_min, post_max)
            pre_whisker_min = [low if added > 0 else np.nan for low, added in zip(pre_min, added_med)]
            pre_whisker_max = [high if added > 0 else np.nan for high, added in zip(pre_max, added_med)]
            _draw_whiskers(x_positions + offset, pre_med, pre_whisker_min, pre_whisker_max)

        plt.xlabel("Number of Qubits")
        plt.ylabel("E-bit Count")
        plt.title(f"E-bit Count vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x_positions, qubit_counts)
        plt.margins(y=0.12)
        plt.legend(loc='upper left')
        plt.savefig(folderpath / "bar_chart_e_bit_count_vs_num_qubits.png", bbox_inches="tight")
        plt.close()

        # Plot time vs num_qubits
        time_max_overall = max(
            (stat["tot_max"] for stats in time_stats.values() for stat in stats if not np.isnan(stat["tot_max"])),
            default=1.0,
        )
        plt.figure(figsize=figsize)

        def formatter(value: float):
            if np.isnan(value):
                return ""
            if value == 0:
                return "0"
            elif value < 1:
                return "~0"
            else:
                return str(round(value))

        for method_idx, method in enumerate(method_names):
            stats = time_stats[method]
            offset = width * method_idx
            color = plt.cm.tab10(method_idx % 10)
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
            rects_low = plt.bar(
                x_positions + offset,
                time_med,
                width,
                label=method,
                color=color,
                yerr=[time_yerr_low, time_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            lower_labels = [
                formatter(time_val) if added >= max(2.0, 0.04 * time_max_overall) else ""
                for time_val, added in zip(time_med, added_med)
            ]
            plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=8)

            total_yerr_low = [
                max(0.0, center - low) if not np.isnan(center) else 0.0
                for center, low in zip(top_med, total_time_min)
            ]
            total_yerr_high = [
                max(0.0, high - center) if not np.isnan(center) else 0.0
                for center, high in zip(top_med, total_time_max)
            ]
            rects_top = plt.bar(
                x_positions + offset,
                added_med,
                width,
                bottom=time_med,
                color=color,
                alpha=0.45,
                yerr=[total_yerr_low, total_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            upper_labels = [formatter(top) for top in top_med]
            plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=8)

            _draw_whiskers(x_positions + offset, top_med, total_time_min, total_time_max)
            time_whisker_min = [low if added > 0 else np.nan for low, added in zip(time_min, added_med)]
            time_whisker_max = [high if added > 0 else np.nan for high, added in zip(time_max, added_med)]
            _draw_whiskers(x_positions + offset, time_med, time_whisker_min, time_whisker_max)

        plt.xlabel("Number of Qubits")
        plt.ylabel("Time (seconds)")
        plt.title(f"Circuit Partitioning Runtime vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x_positions, qubit_counts)
        plt.margins(y=0.12)
        plt.legend(loc='upper left')
        plt.savefig(folderpath / "bar_chart_time_vs_num_qubits.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    plot_results()
