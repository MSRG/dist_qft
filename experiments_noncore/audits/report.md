# Non-Core QFT Transpiled Partitioning — Audits Report (Exp 0, 1, 4)

## Experiment 0 — Transpiler Integrity & Pitfall Audit

- **All exact invariants & unitary fidelity checks passed:** `True`
- **Exact invariant checks (`n=8..48`):** `24/24` passed
- **Unitary fidelity checks (`n=4,6,8`, tol `1e-11`):** `12/12` passed


### Naive Transpiler Pitfalls Observed

| n | Pitfall | Expected 2q | Actual 2q | Impact |
|---:|---|---:|---:|---|
| 8 | `vanilla_pytket_DQCPass` | 40 | 40 | Dropped/elided 0 2q gates |
| 8 | `vanilla_qiskit_opt2` | 40 | 28 | Dropped/elided 12 2q gates |
| 8 | `vanilla_qiskit_opt3` | 40 | 28 | Dropped/elided 12 2q gates |
| 8 | `naive_transpile_tk_to_qiskit` | 40 | 80 | Doubled +40 extra 2q gates |
| 16 | `vanilla_pytket_DQCPass` | 144 | 144 | Dropped/elided 0 2q gates |
| 16 | `vanilla_qiskit_opt2` | 144 | 120 | Dropped/elided 24 2q gates |
| 16 | `vanilla_qiskit_opt3` | 144 | 120 | Dropped/elided 24 2q gates |
| 16 | `naive_transpile_tk_to_qiskit` | 144 | 288 | Doubled +144 extra 2q gates |
| 24 | `vanilla_pytket_DQCPass` | 312 | 312 | Dropped/elided 0 2q gates |
| 24 | `vanilla_qiskit_opt2` | 312 | 276 | Dropped/elided 36 2q gates |
| 24 | `vanilla_qiskit_opt3` | 312 | 276 | Dropped/elided 36 2q gates |
| 24 | `naive_transpile_tk_to_qiskit` | 312 | 624 | Doubled +312 extra 2q gates |
| 32 | `vanilla_pytket_DQCPass` | 544 | 544 | Dropped/elided 0 2q gates |
| 32 | `vanilla_qiskit_opt2` | 544 | 496 | Dropped/elided 48 2q gates |
| 32 | `vanilla_qiskit_opt3` | 544 | 496 | Dropped/elided 48 2q gates |
| 32 | `naive_transpile_tk_to_qiskit` | 544 | 1088 | Doubled +544 extra 2q gates |
| 40 | `vanilla_pytket_DQCPass` | 840 | 834 | Dropped/elided 6 2q gates |
| 40 | `vanilla_qiskit_opt2` | 840 | 780 | Dropped/elided 60 2q gates |
| 40 | `vanilla_qiskit_opt3` | 840 | 780 | Dropped/elided 60 2q gates |
| 40 | `naive_transpile_tk_to_qiskit` | 840 | 1680 | Doubled +840 extra 2q gates |
| 48 | `vanilla_pytket_DQCPass` | 1200 | 1134 | Dropped/elided 66 2q gates |
| 48 | `vanilla_qiskit_opt2` | 1200 | 1128 | Dropped/elided 72 2q gates |
| 48 | `vanilla_qiskit_opt3` | 1200 | 1128 | Dropped/elided 72 2q gates |
| 48 | `naive_transpile_tk_to_qiskit` | 1200 | 2400 | Doubled +1200 extra 2q gates |


## Experiment 1 — Transpiler & SWAP-Orientation Sensitivity (n=8..24, m=2,4)

- **`qiskit_opt1_fwd` vs `qiskit_opt3_no_elide` cost differences:** `0/42` configs.


| Variant | Runs | Wins Pre | Wins Post | Mean Cost Pre | Mean Cost Post |
|---|---:|---:|---:|---:|---:|
| `qiskit_opt1_fwd` | 42 | 26 | 15 | 38.62 | 83.26 |
| `qiskit_opt1_rev` | 42 | 27 | 14 | 37.26 | 82.79 |
| `qiskit_opt3_no_elide` | 42 | 26 | 15 | 38.62 | 83.26 |
| `pytket_dqc_exact` | 42 | 27 | 14 | 37.24 | 80.60 |


## Experiment 4 — Determinism & Multi-Seed Robustness

- **Determinism check (56 pairs, PYTHONHASHSEED=56426435):** `0` mismatches.


### Aggregate Wins by Seed (`n=8..24`)

| Seed (`PYTHONHASHSEED` & Transpiler/Partitioner) | Runs | Wins Pre vs Core+n/2 | Wins Post vs Core+n/2 |
|---:|---:|---:|---:|
| `123456` | 98 | 62 | 32 |
| `987654` | 98 | 61 | 33 |
| `56426435` | 98 | 63 | 36 |


### Per-Method Wins by Seed (`14` runs per seed/method)

| Method | Seed `123456` (pre/post) | Seed `987654` (pre/post) | Seed `56426435` (pre/post) |
|---|---|---|---|
| GCP-S | 8/8 | 8/8 | 8/8 |
| GCP-E | 8/8 | 10/10 | 9/9 |
| FGP-rOEE | 4/4 | 4/4 | 4/4 |
| MLFM_R | 0/0 | 0/0 | 0/0 |
| PYTKET_PE | 14/3 | 14/3 | 14/3 |
| PYTKET_PHE | 14/3 | 14/3 | 14/5 |
| PYTKET_AESD | 14/6 | 11/5 | 14/7 |
