# Non-Core QFT Transpiled Partitioning — Main Experiments Walkthrough (Exp 2 & 3, 5-Run Multi-Seed)

## Headline Answer

**Yes — when compared directly against each core partitioner's actual ending SWAP-layer cost (`core + extra`, adding `+2` e-bits for each mirror SWAP pair `(i, n-1-i)` whose qubits end up on different QPUs in the core final qubit-to-QPU readout), transpiling the ending bit-reversal SWAPs into the QFT circuit wins overwhelmingly across nearly every partitioner.**

Across **357 configurations × 5 distinct seeds = 1,785 runs** (`seeds = {56426435, 123456, 987654, 246810, 135791}`) compared directly against **matched 5-seed `core + extra` baselines** ([exp2_core_baselines.csv](results/exp2_core_baselines.csv), 595 rows with full `placement_final`, `cross_qpu_swap_pairs`, and `extra_swap_ebits`) in [exp2_scaling.csv](results/exp2_scaling.csv) and [exp2_scaling_summary.csv](results/exp2_scaling_summary.csv) (`few_qpus` `m ∈ {2, 4}`, `n ∈ {8..48}`; `many_qpus` `qpu_size=8`, `m ∈ {2..6}` across `qiskit_opt1_fwd`, `qiskit_opt1_rev`, and `pytket_dqc_exact`):

- **Average across 5 runs (Mean) beating matched same-method `core + extra SWAPs` (Mean):**
  - **292 / 357 configs** pre-extraction *(vs. 217/357 against `core + floor(n/2)`)*
  - **172 / 357 configs** post-extraction *(vs. 98/357 against `core + floor(n/2)`)*
- **Minimum across 5 runs (Min) beating matched same-method `core + extra SWAPs` (Min):**
  - **281 / 357 configs** pre-extraction *(vs. 225/357 against `core + floor(n/2)`)*
  - **175 / 357 configs** post-extraction *(vs. 108/357 against `core + floor(n/2)`)*
- **Configs beating ALL four analytical non-core baselines (`GATE_PACKED + n/2`, `DETACHED_GATE + n/2`, `TWO_PHASE`, `LINEAR_TOPOLOGY`):**
  - **Mean:** **140 / 357** pre-extraction (**20 / 357** post-extraction)
  - **Min:** **142 / 357** pre-extraction (**24 / 357** post-extraction)
  - Including `GCP-E` at `m=2` up to **`n=32`** both pre- and post-extraction (`6.0` mean / `6` min vs `8` at `n=8`; `12.8` mean / `12` min vs `16` at `n=16`; `22.6` mean / `20` min vs `24` at `n=24`; `31.2` mean / `30` min vs `32` at `n=32`).

---

## Files & Runner

- **Partitioner Readout & Cost Helper:** `run_partitioner` / `compute_extra_swap_cost` in [partitioners.py](partitioners.py)
- **Runner:** [run_experiments.sh](run_experiments.sh) (runs `--exp main --seeds 56426435,123456,987654,246810,135791 --workers 12 --resume` + `--target main`)
- **Matched Core Baselines with Final Qubit-to-QPU Readout (595 rows, 5 seeds):** [exp2_core_baselines.csv](results/exp2_core_baselines.csv)
- **Raw Non-Core Results (1,785 runs):** [exp2_scaling.csv](results/exp2_scaling.csv)
- **Aggregated Mean/Std/Min/Max (357 configs):** [exp2_scaling_summary.csv](results/exp2_scaling_summary.csv)
- **Mechanism & Aggregation JSON:** [exp3_mechanism.json](results/exp3_mechanism.json)
- **Full Report & Tables (Exp 2A Mean + Exp 2B Min):** [report.md](report.md)
- **Plots (Mean with ▼ Min overlay + dedicated `_min` plots):** [plots](plots)

---

## Core QFT Final Qubit-to-QPU Readout & Extra SWAP Cost

Reading each partitioner's final `qubit -> QPU` mapping after partitioning the core QFT circuit reveals that most methods leave `66%–97%` of mirror pairs `(i, n-1-i)` on **different** QPUs (incurring `+2` e-bits per cross-QPU SWAP, i.e., `0.665n–0.969n` extra e-bits on average — significantly higher than the idealized `+floor(n/2) = 0.5n` term):

| Method | Core Runs | Core Final Mirror Co-location | Cross-QPU SWAP Frac | Mean Extra SWAP E-bits | Min–Max Extra E-bits | Mean Extra / n |
|---|---:|---:|---:|---:|---:|---:|
| `GCP-S` | 85 | 26.93% | 73.07% | 21.15 | 4–44 | 0.731 |
| `GCP-E` | 85 | 25.38% | 74.62% | 21.11 | 8–44 | 0.746 |
| `FGP-rOEE` | 85 | 5.39% | 94.61% | 27.18 | 8–48 | 0.946 |
| `MLFM_R` | 85 | 3.14% | 96.86% | 28.24 | 8–48 | 0.969 |
| `PYTKET_PE` | 85 | 27.94% | 72.06% | 21.36 | 0–48 | 0.721 |
| `PYTKET_PHE` | 85 | 28.55% | 71.45% | 21.20 | 0–48 | 0.715 |
| `PYTKET_AESD` | 85 | 33.49% | 66.51% | 20.28 | 0–42 | 0.665 |

---

## Scaling Results & Per-Method Breakdown vs `core + extra SWAPs`

![Delta Heatmap vs Core + extra SWAPs — Mean](plots/delta_vs_core_plus_extra.png)
![Delta Heatmap vs Core + extra SWAPs — Min](plots/delta_vs_core_plus_extra_min.png)
![Relative Change (%) Heatmap vs Core + extra SWAPs — Mean](plots/rel_delta_vs_core_plus_extra.png)
![Relative Change (%) Heatmap vs Core + extra SWAPs — Min](plots/rel_delta_vs_core_plus_extra_min.png)

| Method | Configs | Mean Wins vs Core+extra (Pre / Post) | Min Wins vs Core+extra (Pre / Post) | Individual Run Wins (Pre / Post) | Mean Non-Core SWAP Co-location | Mean Merged QFT+SWAP Hyperedges |
|---|---:|---:|---:|---:|---:|---:|
| `GCP-E` | 51 | **51** / **51** | **51** / **51** | 251 / 248 (of 255) | 60.55% | 0.82 |
| `FGP-rOEE` | 51 | **51** / **51** | **51** / **51** | 255 / 255 (of 255) | 96.83% | 0.00 |
| `GCP-S` | 51 | **37** / **37** | **37** / **37** | 167 / 167 (of 255) | 66.69% | 0.00 |
| `PYTKET_PE` | 51 | **51** / 8 | 48 / 10 | 249 / 46 (of 255) | **100.00%** | 12.18 |
| `PYTKET_PHE` | 51 | **51** / 10 | 48 / 9 | 249 / 59 (of 255) | **100.00%** | 12.18 |
| `PYTKET_AESD` | 51 | **51** / 15 | 46 / 17 | 236 / 95 (of 255) | 93.18% | 12.65 |
| `MLFM_R` | 51 | **0** / **0** | **0** / **0** | 0 / 0 (of 255) | **3.14%** | 0.82 |

![Few QPUs 2 QPUs Pre-Extraction (Mean + Min)](plots/few_qpus_2qpus_pre.png)
![Few QPUs 2 QPUs Post-Extraction (Mean + Min)](plots/few_qpus_2qpus_post.png)
![Few QPUs 4 QPUs Pre-Extraction (Mean + Min)](plots/few_qpus_4qpus_pre.png)
![Many QPUs Pre-Extraction (Mean + Min)](plots/many_qpus_pre.png)

---

## Key Insights (`noncore + transpiled` vs `core + extra`)

1. **`GCP-E` and `FGP-rOEE` Win 100% of Configurations (`51/51` Pre & Post, Mean & Min):**
   - On core QFT, `GCP-E` leaves `74.62%` of mirror pairs cross-QPU (`extra ≈ 0.746n`) and `FGP-rOEE` leaves `94.61%` cross-QPU (`extra ≈ 0.946n`). When the SWAP layer is transpiled directly into the circuit, both partitioners exploit mirror-pair placement to beat `core + extra` in **every single configuration** (`51/51` pre and post).
2. **`GCP-S` Wins Jump from `23/51` to `37/51` (Pre & Post):**
   - Accounting for the actual `0.731n` ending SWAP penalty makes transpiled `GCP-S` strictly better in `37/51` configs on both mean and min.
3. **Pytket Methods (`PYTKET_PE`, `PYTKET_PHE`, `PYTKET_AESD`):**
   - Win **51/51** pre-extraction on mean (`46–48/51` on min because on a few small-`n` core seeds static placement fortuitously co-located all mirror pairs with `extra = 0`). Post-extraction remains constrained by the 2-comm-qubit cap (`8–15/51` mean, `9–17/51` min).
4. **`MLFM_R` Ties `core + extra` on `QK-rev`/`TK` (`0/51` Strict Wins):**
   - `MLFM_R` keeps the same contiguous-block placement on both core and non-core (`3.14%` mirror co-location, `extra ≈ 0.969n`); on `QK-rev`/`TK` it packs each cross-QPU SWAP to `2` e-bits (tying `core + extra` with `Δ = 0`), whereas on `QK-fwd` it pays `3` e-bits per cross-QPU SWAP (`Δ > 0`).

![Mirror-Pair Co-Location vs E-bit Savings (Mean)](plots/mechanism_colocation_vs_savings.png)

---

## Upstream Package Errors Isolated (4 of 1,785 Non-Core Runs; 0 of 595 Core Runs)

All **595/595 core baseline runs** completed with `extract_status = ok` (0 errors, 0 timeouts, and 0 `core_pre`/`core_post` mismatches vs. the prior run). Because each non-core config was run across 5 seeds, **all 357/357 configs have valid mean and min values for both pre- and post-extraction**. Only 4 individual non-core runs hit upstream bugs:
- **DisQCO `PartitionedCircuitExtractor` (`extractor_error`, 3/1,785 runs):** `few_qpus m=2, n=48 pytket_dqc_exact GCP-E` (seed `56426435`), `few_qpus m=4, n=48 qiskit_opt1_rev GCP-E` (seed `123456`), and `few_qpus m=4, n=48 pytket_dqc_exact GCP-E` (seed `56426435`). `cost_pre` and placement metadata are preserved.
- **`pytket_dqc_cpp` `VertexCover` (`partitioner_error`, 1/1,785 runs):** `many_qpus m=6, n=48 pytket_dqc_exact PYTKET_AESD` (seed `56426435`).
