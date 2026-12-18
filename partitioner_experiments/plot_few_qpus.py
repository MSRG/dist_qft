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

            for n, group in grouped.items():
                qubit_counts[method_name].append(n)
                pre_med, pre_min, pre_max = _agg_median_minmax([r.get("pre") for r in group])
                post_med, post_min, post_max = _agg_median_minmax([r.get("post") for r in group])
                e_bit_stats[method_name].append({
                    "pre_med": pre_med, "pre_min": pre_min, "pre_max": pre_max,
                    "post_med": post_med, "post_min": post_min, "post_max": post_max,
                })

                t_med, t_min, t_max = _agg_median_minmax([r.get("time") for r in group])
                tot_med, tot_min, tot_max = _agg_median_minmax(
                    [r["time"] + r["time_fixing"] for r in group if r.get("time") is not None and r.get("time_fixing") is not None]
                )
                time_stats[method_name].append({
                    "t_med": t_med, "t_min": t_min, "t_max": t_max,
                    "tot_med": tot_med, "tot_min": tot_min, "tot_max": tot_max,
                })

        for i in range(len(method_names) - 1):
            assert qubit_counts[method_names[i]] == qubit_counts[method_names[i + 1]], (
                f"Qubit counts do not match across methods {method_names[i]} and {method_names[i + 1]}"
            )
        qubit_counts = qubit_counts[method_names[0]]
        x = np.arange(len(qubit_counts))

        # Plotting
        width = 1 / (len(method_names) + 1)  # the width of the bars
        figsize = (width * len(qubit_counts) * 30, 5)

        y_max_ebit = max(
            (s["post_max"] for stats in e_bit_stats.values() for s in stats if not np.isnan(s["post_max"])),
            default=1.0,
        )

        # Plot e-bit count vs num_qubits, stacked like the times: the bottom
        # segment is the pre-extraction median cost and the upper segment is the
        # e-bits added by circuit extraction, with (min, max) whiskers across seeds.
        plt.figure(figsize=figsize)
        for i, method in enumerate(method_names):
            stats = e_bit_stats[method]
            offset = width * i
            color = plt.cm.tab10(i % 10)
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
            rects_low = plt.bar(
                x + offset,
                pre_med,
                width,
                label=method,
                color=color,
                yerr=[pre_yerr_low, pre_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            lower_labels = [
                _fmt_num(pre) if add >= max(2.0, 0.04 * y_max_ebit) else ""
                for pre, add in zip(pre_med, added_med)
            ]
            plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=8)

            top_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(top_med, post_min)]
            top_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(top_med, post_max)]
            rects_top = plt.bar(
                x + offset,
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

            _draw_whiskers(x + offset, top_med, post_min, post_max)
            pre_whisker_min = [lo if add > 0 else np.nan for lo, add in zip(pre_min, added_med)]
            pre_whisker_max = [hi if add > 0 else np.nan for hi, add in zip(pre_max, added_med)]
            _draw_whiskers(x + offset, pre_med, pre_whisker_min, pre_whisker_max)

        plt.xlabel("Number of Qubits")
        plt.ylabel("Min E-bit Count")
        plt.title(f"E-bit Count (median with min/max, distribution + extraction overhead) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x, qubit_counts)
        plt.margins(y=0.12)
        plt.legend(loc='upper left')
        plt.savefig(folderpath / "bar_chart_e_bit_count_vs_num_qubits.png", bbox_inches="tight")
        plt.close()

        # Plot time vs num_qubits
        t_max_overall = max(
            (s["tot_max"] for stats in time_stats.values() for s in stats if not np.isnan(s["tot_max"])),
            default=1.0,
        )
        plt.figure(figsize=figsize)

        def formatter(f: float):
            if np.isnan(f):
                return ""
            if f == 0:
                return "0"
            elif f < 1:
                return "~0"
            else:
                return str(round(f))

        for i, method in enumerate(method_names):
            stats = time_stats[method]
            offset = width * i
            color = plt.cm.tab10(i % 10)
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
            rects_low = plt.bar(
                x + offset,
                t_med,
                width,
                label=method,
                color=color,
                yerr=[t_yerr_low, t_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            lower_labels = [
                formatter(t) if add >= max(2.0, 0.04 * t_max_overall) else ""
                for t, add in zip(t_med, added_med)
            ]
            plt.bar_label(rects_low, labels=lower_labels, padding=3, fontsize=8)

            tot_yerr_low = [max(0.0, c - lo) if not np.isnan(c) else 0.0 for c, lo in zip(top_med, tot_min)]
            tot_yerr_high = [max(0.0, hi - c) if not np.isnan(c) else 0.0 for c, hi in zip(top_med, tot_max)]
            rects_top = plt.bar(
                x + offset,
                added_med,
                width,
                bottom=t_med,
                color=color,
                alpha=0.45,
                yerr=[tot_yerr_low, tot_yerr_high],
                error_kw={"elinewidth": 0, "ecolor": "none"},
            )
            upper_labels = [formatter(top) for top in top_med]
            plt.bar_label(rects_top, labels=upper_labels, padding=3, fontsize=8)

            _draw_whiskers(x + offset, top_med, tot_min, tot_max)
            t_whisker_min = [lo if add > 0 else np.nan for lo, add in zip(t_min, added_med)]
            t_whisker_max = [hi if add > 0 else np.nan for hi, add in zip(t_max, added_med)]
            _draw_whiskers(x + offset, t_med, t_whisker_min, t_whisker_max)

        plt.xlabel("Number of Qubits")
        plt.ylabel("Time (seconds)")
        plt.title(f"Time (median with min/max, partitioning + to_circuit) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x, qubit_counts)
        plt.margins(y=0.12)
        plt.legend(loc='upper left')
        plt.savefig(folderpath / "bar_chart_time_vs_num_qubits.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    plot_results()
