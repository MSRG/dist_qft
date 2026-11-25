from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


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
        folderpath = Path(f'./results_few_qpus/{num_partitions}_qpus/')

        # Initialize data storage
        qubit_counts = {method:[] for method in method_names}
        e_bit_counts = {method:[] for method in method_names}
        e_bit_counts_post = {method:[] for method in method_names}
        times = {method:[] for method in method_names}
        times_fixing = {method:[] for method in method_names}

        for filename, method_name in zip(result_filenames, method_names):

            filepath = folderpath / filename

            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if "num_qubits" in line:
                        qubit_count = int(line.split(",")[1].split("=")[1])
                        qubit_counts[method_name].append(qubit_count)
                    elif "Min e-bit count" in line:
                        e_bit_count = int(line.split(":")[1].strip())
                        e_bit_counts[method_name].append(e_bit_count)
                    elif "Post-extraction e-bit count" in line:
                        e_bit_count_post = int(line.split(":")[1].strip())
                        e_bit_counts_post[method_name].append(e_bit_count_post)
                    elif "Time taken" in line:
                        time = float(line.split(":")[1].split()[0].strip())
                        times[method_name].append(time)
                    elif "Time_fixing taken" in line:
                        time_fixing = float(line.split(":")[1].split()[0].strip())
                        times_fixing[method_name].append(time_fixing)

        for i in range(len(method_names)-1):
            assert qubit_counts[method_names[i]] == qubit_counts[method_names[i+1]], f"Qubit counts do not match across methods {method_names[i]} and {method_names[i+1]}"
        qubit_counts = qubit_counts[method_names[0]]
        x = np.arange(len(qubit_counts))

        # Plotting
        width = 1 / (len(method_names)+1)  # the width of the bars
        figsize=(width*len(qubit_counts)*30, 5)

        # Plot e-bit count vs num_qubits, stacked like the times: the bottom
        # segment is the pre-extraction cost and the upper segment is the
        # e-bits added by circuit extraction, so the bar height is the
        # post-extraction (total) e-bit count.
        plt.figure(figsize=figsize)
        for i, (method, e_bit_count) in enumerate(e_bit_counts.items()):
            offset = width * i
            color = plt.cm.tab10(i % 10)
            e_bit_count_added = [max(0, post - pre) for pre, post in zip(e_bit_count, e_bit_counts_post[method])]
            rects = plt.bar(x + offset, e_bit_count, width, label=method, color=color)
            lower_labels = [pre if added >= 2 else "" for pre, added in zip(e_bit_count, e_bit_count_added)]
            plt.bar_label(rects, labels=lower_labels, padding=3, fontsize=8)
            rects = plt.bar(x + offset, e_bit_count_added, width, bottom=e_bit_count, color=color, alpha=0.45)
            plt.bar_label(rects, padding=3, fontsize=8)
        plt.xlabel("Number of Qubits")
        plt.ylabel("Min E-bit Count")
        plt.title(f"E-bit Count (distribution + extraction overhead) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x, qubit_counts)
        plt.legend(loc='upper left', ncols=len(method_names))
        plt.legend()
        plt.savefig(folderpath / "bar_chart_e_bit_count_vs_num_qubits.png")
        
        # Plot time vs num_qubits
        plt.figure(figsize=figsize)
        def formatter(f: float):
            if f == 0:
                return "0"
            elif f < 1:
                return "~0"
            else:
                return str(int(f))
        for i, (method, time) in enumerate(times.items()):
            offset = width * i
            color = plt.cm.tab10(i % 10)
            # The upper label shows the cumulative total, so only print the
            # lower label when the two values are at least 2 apart.
            lower_labels = [formatter(t) if tf >= 2 else "" for t, tf in zip(time, times_fixing[method])]
            rects = plt.bar(x + offset, time, width, label=method, color=color)
            plt.bar_label(rects, labels=lower_labels, padding=3, fontsize=8)
            rects = plt.bar(x + offset, times_fixing[method], width, bottom=time, color=color, alpha=0.45)
            plt.bar_label(rects, fmt=formatter, padding=3, fontsize=8)
        plt.xlabel("Number of Qubits")
        plt.ylabel("Time (seconds)")
        plt.title(f"Time (partitioning + to_circuit) vs. Number of Qubits ({num_partitions} QPUs)")
        plt.xticks(x, qubit_counts)
        plt.legend(loc='upper left', ncols=len(method_names))
        plt.legend()
        plt.savefig(folderpath / "bar_chart_time_vs_num_qubits.png")

if __name__ == "__main__":
    plot_results()