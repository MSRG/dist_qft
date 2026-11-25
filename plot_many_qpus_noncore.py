from math import floor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _add_swap_ebits(count, num_qubits):
    """Non-core QFT: add the floor(n/2) end-of-circuit teleportation e-bits."""
    return count + floor(num_qubits / 2)


def plot_results():
    # Define file paths
    core_result_filenames = [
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
    core_method_names = [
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
    noncore_result_filenames = [
        "results-data-linear-topology.txt",
        "results-data-two-phase.txt",
    ]
    noncore_method_names = [
        "Linear Topology",
        "Two-phase",
    ]
    result_filenames = core_result_filenames + noncore_result_filenames
    method_names = core_method_names + noncore_method_names
    colors = [*plt.cm.tab10.colors, "teal"]

    read_folderpath = Path(f'./results_many_qpus/')
    write_folderpath = Path(f'./results_many_qpus_noncore/')
    write_folderpath.mkdir(parents=True, exist_ok=True)

    # Initialize data storage
    qpu_sizes = {method:[] for method in method_names}
    qubit_counts = {method:[] for method in method_names}
    partition_counts = {method:[] for method in method_names}
    e_bit_counts = {method:[] for method in method_names}
    e_bit_counts_post = {method:[] for method in method_names}
    times = {method:[] for method in method_names}
    times_fixing = {method:[] for method in method_names}
    

    for filename, method_name in zip(result_filenames, method_names):
        folderpath = read_folderpath if method_name in core_method_names else write_folderpath
        filepath = folderpath / filename

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if "qpu_size" in line:
                    qpu_size = int(line.split(",")[0].split("=")[1])
                    qpu_sizes[method_name].append(qpu_size)
                if "num_qubits" in line:
                    qubit_count = int(line.split(",")[1].split("=")[1])
                    qubit_counts[method_name].append(qubit_count)
                if "num_qubits" in line:
                    partition_count = int(line.split(",")[2].split("=")[1])
                    partition_counts[method_name].append(partition_count)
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
        assert partition_counts[method_names[i]] == partition_counts[method_names[i+1]], f"Partition count do not match across methods {method_names[i]} and {method_names[i+1]}"
    partition_counts = partition_counts[method_names[0]]
    x = np.arange(len(partition_counts))

    qpu_size = qpu_sizes[method_names[0]][0]

    # Plotting
    width = 1 / (len(method_names)+1)  # the width of the bars
    figsize=(width*len(partition_counts)*30, 5)

    # Stack the increase from pre- to post-extraction cost for core results,
    # or the gap between lower and upper bounds for analytical results.
    plt.figure(figsize=figsize)
    for i, (method, e_bit_count) in enumerate(e_bit_counts.items()):
        offset = width * i
        color = colors[i]
        e_bit_count_post = e_bit_counts_post[method]
        if method in core_method_names:
            e_bit_count = [_add_swap_ebits(ebits, num_qubits) for ebits, num_qubits in zip(e_bit_count, qubit_counts[method])]
            e_bit_count_post = [_add_swap_ebits(ebits, num_qubits) for ebits, num_qubits in zip(e_bit_count_post, qubit_counts[method])]
        e_bit_count_added = [max(0, post - pre) for pre, post in zip(e_bit_count, e_bit_count_post)]
        rects = plt.bar(x + offset, e_bit_count, width, label=method, color=color)
        lower_labels = [pre if added >= 2 else "" for pre, added in zip(e_bit_count, e_bit_count_added)]
        plt.bar_label(rects, labels=lower_labels, padding=3, fontsize=8)
        rects = plt.bar(x + offset, e_bit_count_added, width, bottom=e_bit_count, color=color, alpha=0.45)
        plt.bar_label(rects, padding=3, fontsize=8)
    plt.xlabel("Number of QPUs")
    plt.ylabel("E-bit Count")
    plt.title(f"Non-core E-bit Count vs. Number of {qpu_size}-qubit QPUs")
    plt.xticks(x, partition_counts)
    plt.legend(loc='upper left', ncols=len(method_names))
    plt.legend()
    plt.savefig(write_folderpath / "bar_chart_e_bit_count_vs_num_qpus.png")
    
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
        color = colors[i]
        # The upper label shows the cumulative total, so only print the
        # lower label when the two values are at least 2 apart.
        lower_labels = [formatter(t) if tf >= 2 else "" for t, tf in zip(time, times_fixing[method])]
        rects = plt.bar(x + offset, time, width, label=method, color=color)
        plt.bar_label(rects, labels=lower_labels, padding=3, fontsize=8)
        rects = plt.bar(x + offset, times_fixing[method], width, bottom=time, color=color, alpha=0.45)
        plt.bar_label(rects, fmt=formatter, padding=3, fontsize=8)
    plt.xlabel("Number of QPUs")
    plt.ylabel("Time (seconds)")
    plt.title(f"Time (partitioning + to_circuit) vs. Number of {qpu_size}-qubit QPUs")
    plt.xticks(x, partition_counts)
    plt.legend(loc='upper left', ncols=len(method_names))
    plt.legend()
    plt.savefig(write_folderpath / "bar_chart_time_vs_num_qpus.png")

if __name__ == "__main__":
    plot_results()