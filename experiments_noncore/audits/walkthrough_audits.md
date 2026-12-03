# Non-Core QFT Transpiled Partitioning — Audits Walkthrough (Exp 0, 1, 4)

## Overview

The audit suite in [audits](.) verifies that every circuit fed into the main scaling experiments is unitarily exact, free of dropped small-angle gates, free of SWAP elision, free of 2-qubit gate doubling across frameworks, and bit-for-bit reproducible under `PYTHONHASHSEED` and all transpiler/partitioner seeds.

- **Runner:** [run_audits.sh](run_audits.sh) (runs `test_invariants`, `--exp audits`, `--target audits`)
- **Audit Results:** [exp0_audit.json](results/exp0_audit.json), [exp1_variants.csv](results/exp1_variants.csv), [exp4_reproducibility.csv](results/exp4_reproducibility.csv)
- **Audit Report:** [report.md](report.md)

---

## Exp 0 — Transpiler Integrity & Pitfall Audit

Running [test_invariants.py](../test_invariants.py) and Exp 0 ([exp0_audit.json](results/exp0_audit.json)) verified:
- **Exact gate & angle invariants (`n ∈ {8, 16, 24, 32, 40, 48}`):** `24/24` passed (`expected_2q = n(n-1)/2 + 3*floor(n/2)`).
- **Unitary equivalence (`n ∈ {4, 6, 8}`):** `12/12` passed (`|Tr(U_ref† U)| / 2^n == 1.0 ± 1e-11` for both Qiskit and Pytket circuits).

### Naive Transpiler Pitfalls Proven & Avoided

| Pitfall | Effect at `n=48` (`expected = 1200` 2q gates) | Mitigation in `circuits.py` |
|---|---|---|
| Vanilla `pytket-dqc` `DQCPass()` | Drops **66** small-angle `CU1` gates (`1134` left; 6 dropped at `n=40`) via `RemoveRedundancies()` | Apply `DQCPass()` only to a 2q `SWAP` template; never call `RemoveRedundancies()` on the QFT circuit |
| Vanilla Qiskit `opt=2` / `opt=3` | Elides all **72** SWAP `cp` gates (`1128` left) into `final_layout = [47..0]` | Strip `ElidePermutations` from preset pass manager (`opt=3`) or use `opt=1` with `approximation_degree=1.0` |
| Naive `transpile(tk_to_qiskit(tk), ['u','cp'])` | Doubles 2q gates to **2400** (`BasisTranslator` routes `cu1 → cx → 2 cp`) | Direct 1-to-1 gate mapping (`CU1(α) ↔ cp(α·π)`) |

*(Note: `pytket` natively clamps `CU1(1/2^k)` parameters `< 1e-11` (`k >= 37`) to `0.0` while keeping the `CU1` gate object in the circuit — matching `main_few_qpus.py` — so `assert_exact_noncore_qft_invariants` verifies `0` dropped gates and exact angles for all `k <= 36` on Pytket-originating circuits and all `k <= 47` on Qiskit-originating circuits.)*

---

## Exp 1 — Transpiler & SWAP-Orientation Sensitivity (`n=8..24, m=2,4`)

Across all 4 variants × 7 partitioners (`42` configs per variant, `168` total rows in [exp1_variants.csv](results/exp1_variants.csv)):
- `qiskit_opt1_fwd` and `qiskit_opt3_no_elide` produced **0/42 cost differences** (`mean_pre = 38.62`, `mean_post = 83.26`), so `qiskit_opt3_no_elide` was pruned from Exp 2.
- Reversing Qiskit SWAP argument order (`qiskit_opt1_rev`: `swap(n-1-i, i)`) shifts Qiskit's leading `H` gate onto low-index qubits, cancelling `H(0)` from the core QFT and improving mean pre-extraction cost (`38.62 → 37.26`), closely matching `pytket_dqc_exact` (`37.24` pre, `80.60` post).

---

## Exp 4 — Determinism & Multi-Seed Robustness

- **Bit-for-bit Determinism:** Two independent fresh subprocesses across `56` configs (`n ∈ {8, 16}`, `m ∈ {2, 4}`, `PYTHONHASHSEED=56426435`, `SEED=56426435`) produced **0 mismatches** in `cost_pre`, `cost_post`, co-location, or placements.
- **Multi-Seed Robustness (`PYTHONHASHSEED = SEED ∈ {123456, 987654, 56426435}`, `98` runs/seed across `n ∈ {8, 16, 24}`):**
  - Seed `123456`: **62** wins pre, **32** wins post (`PYTKET_PE/PHE/AESD`: `14/14` pre; `GCP-E`: `8/8`)
  - Seed `987654`: **61** wins pre, **33** wins post (`PYTKET_PE/PHE`: `14/14` pre; `GCP-E`: `10/10`)
  - Seed `56426435`: **63** wins pre, **36** wins post (`PYTKET_PE/PHE/AESD`: `14/14` pre; `GCP-E`: `9/9`)
