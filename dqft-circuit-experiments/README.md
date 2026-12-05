# Distributed QFT Circuit Experiments (Q-DICE)

Implementation, Q-DICE emulation, and benchmarking (simulation and quantum hardware) of a
**distributed Quantum Fourier Transform (QFT)** spanning multiple devices with
no direct qubit coupling between them. Cross-device controlled-phase rotations
are implemented via cat-entangler / cat-disentangler gate teleportation gadgets
over shared entangled ("e-bit") pairs (Vernec, Silver, & Jacobsen,
arXiv:2606.18494v2).

Distributed QPU stitching/slicing, boundary-aware layout mapping, and nonlocal
interconnect noise modeling are powered by the **Q-DICE** framework
(`qdice-emulator`, Silver, Vernec, & Jacobsen, arXiv:2606.11340).

## Repository layout

```
src/dqft/
├── circuit.py        # cat-entangler/disentangler primitives + gate-packed & naive dQFT builders
├── benchmarks.py     # compute-uncompute benchmark circuit & transpiled batch generation
├── qdice_adapter.py  # Q-DICE adapter (stitched IonQ Forte Enterprise 1 & sliced FakeBrisbane)
├── hardware.py       # IBM Quantum Runtime connection & job submission
├── analysis.py       # counts cleaning + fidelity computation
└── plotting.py       # experiment & figure plotting helpers (Figs. 15-19 + regime comparison)

scripts/
├── demos.py                  # ebit / qft / layout demos
├── hardware_job.py           # submit & analyze real IBM Quantum Runtime jobs
└── run_circuit_experiments.py # run distributed QFT circuit experiments (Figs. 15-19)

results/
└── circuit_experiments/      # circuit experiment results & Figs. 15-19

tests/
├── test_circuits.py                 # structural & noiseless smoke tests
└── test_circuit_experiments.py      # parameterized IonQ & FakeBrisbane Q-DICE tests
```

## Setup

Dependencies—including `qdice-emulator` pinned to a specific commit of
`https://github.com/MSRG/Q-DICE` via `[tool.uv.sources]`—are declared in
`pyproject.toml`. From `dqft-circuit-experiments/`, run:

```bash
uv sync
```

For real IBM Quantum hardware submission (`scripts/hardware_job.py`), create a
user-supplied `.env` file (never commit tokens to source) with:

```bash
IBM_QUANTUM_TOKEN=<your-token>
IBM_QUANTUM_INSTANCE=<your-crn-or-instance>
# IBM_QUANTUM_ACCOUNT=dqft  # optional
```

## Usage

```bash
# No hardware/credentials needed:
uv run python scripts/demos.py ebit
uv run python scripts/demos.py qft
uv run python scripts/demos.py layout --no-draw
uv run python scripts/run_circuit_experiments.py                                         # default: 2x IonQ Forte Enterprise 1 (Main_et_al)
uv run python scripts/run_circuit_experiments.py --regimes Main_et_al Pompili_et_al      # IonQ multi-regime entanglement comparison
uv run python scripts/run_circuit_experiments.py --backend fake_brisbane --regimes Chou_et_al Main_et_al

# Run tests:
uv run pytest

# Requires user-supplied .env with IBM Quantum credentials:
uv run --env-file .env python scripts/hardware_job.py submit --backend ibm_brisbane --shots 200
uv run --env-file .env python scripts/hardware_job.py analyze --job-id <job-id-from-above>
```

## How it works

1. **`circuit.py`** — defines the cat-entangler / cat-disentangler primitives
   and builds both gate-packed (`qft_circuit_dist`) and naive
   (`qft_circuit_dist_naive`) distributed QFT circuits.
2. **`benchmarks.py`** — wraps the distributed QFT ($n \ge 2$) in
   compute-uncompute circuits (one per basis input `|x>`) whose ideal noiseless
   output is always the all-zero bitstring, and builds native-gate batches from
   a single mapped core.
3. **`qdice_adapter.py`** — provides the backend-specific glue for Q-DICE:
   - **IonQ Forte Enterprise 1 (default)**: `build_ionq_qpu()` /
     `stitch_ionq_backend()` construct two 36-qubit all-to-all trapped-ion
     `qdice.QPUBackend`s (`dev0`: `0..35`, `dev1`: `36..71`) stitched via
     `qdice.stitch_qpus()` across photonic link `(0, 36)`, and
     `build_ionq_base_noise_model()` / `build_ionq_qdice_noise_model()` merge
     calibrated intra-QPU noise (99.95% 1Q, 99.6% 2Q `rzz`, 99.61% SPAM,
     $T_1 = 10\,\text{s}$, $T_2 = 1\,\text{s}$) with Q-DICE's
     entanglement-mediated link channels (`Main_et_al`, `Pompili_et_al`, etc.).
   - **IBM FakeBrisbane (optional)**: `wrap_qiskit_backend()` /
     `slice_brisbane_backend()` wrap `FakeBrisbane` and slice virtual QPUs via
     `qdice.slice_qpu()`, and `build_qdice_noise_model()` merges symmetrized
     local noise with Q-DICE's Hamiltonian- or entanglement-mediated link
     channels.
   - `map_dqft_circuit()` maps circuits onto either backend via
     `qdice.distributed_aware_mapping()`.
4. **`run_circuit_experiments.py` / `plotting.py`** — sweeps QFT size
   $n = 2, 3, \dots$ until average fidelity drops below 1% and generates
   Figures 15–19 plus a cross-regime comparison plot.
5. **`hardware.py` / `analysis.py`** — submit Q-DICE-mapped circuits to real
   IBM Quantum Runtime hardware and compute per-size fidelities.

## Divergences & Extensions from Upstream Q-DICE

The upstream `qdice-emulator` package (`MSRG/Q-DICE`) focuses on core
slicing/stitching, nonlocal link Kraus channels, and boundary-aware mapping,
intentionally leaving vendor SDK integration as an extension point.
`qdice_adapter.py` and `run_circuit_experiments.py` introduce five specific
extensions/divergences:

1. **Backend ingestion, IonQ stitching (`stitch_ionq_backend`), and compact Brisbane slicing (`slice_brisbane_backend`)**
   - Upstream Q-DICE provides a framework-agnostic `QPUBackend` dataclass with
     no built-in Qiskit or IonQ loader. `build_ionq_qpu()` +
     `stitch_ionq_backend()` build and stitch two 36-qubit all-to-all IonQ
     Forte Enterprise 1 QPUs via `qdice.stitch_qpus()`, while
     `wrap_qiskit_backend()` extracts `FakeBrisbane`'s 127 qubits, coupling
     map, and Eagle r3 basis gates (`ecr`, `id`, `rz`, `sx`, `x`).
   - For `FakeBrisbane`, rather than partitioning the chip into two full halves (`0..70` and
     `71..126`), `slice_brisbane_backend()` calls `qdice.slice_qpu()` with three
     partitions—compact connected subgraphs `dev0` (around port `66`) and `dev1`
     (around port `73`) sized to the circuit, plus a disconnected `unused`
     partition for the remaining physical qubits. This matches the physical
     qubit pools from the IBM Brisbane hardware experiments and avoids random
     placements 10+ hops from the bridge that blow up SWAP depth and active
     qubit count.

2. **Hybrid intra-QPU + nonlocal noise model (`build_ionq_qdice_noise_model` / `build_qdice_noise_model`)**
   - Upstream `qdice.build_density_matrix_noise_model()` starts from an empty
     `NoiseModel()` and injects errors *only* on nonlocal edges, leaving all
     local gates and measurements ideal.
   - By default, `build_ionq_qdice_noise_model()` attaches calibrated IonQ Forte
     Enterprise 1 thermal + depolarizing + SPAM errors (`build_ionq_base_noise_model()`)
     and replaces only the nonlocal `rzz` error on `(0, 36)` with Q-DICE's
     `entanglement_link_kraus()` channel (`Main_et_al`, `Pompili_et_al`, etc.);
     similarly, `build_qdice_noise_model()` starts from
     `NoiseModel.from_backend(FakeBrisbane())` and replaces `(66, 73)` with
     Q-DICE's `hamiltonian_link_kraus()` or `entanglement_link_kraus()` channel.
     Pass `--link-only` to `run_circuit_experiments.py` to disable local
     noise and delegate directly to `qdice.build_density_matrix_noise_model()`.

3. **Bidirectional `ecr` noise registration (`build_brisbane_base_noise_model`)**
   - `FakeBrisbane` has a **directed** coupling map where 62 of 144 `ecr` edges
     are calibrated in descending index order (including `(67, 66)`, `(73, 66)`,
     `(85, 73)`, and `(85, 84)`), and `NoiseModel.from_backend()` attaches local
     `ecr` noise strictly to those ordered pairs.
   - Upstream `qdice.QPUBackend` normalizes every edge to `(min(a, b), max(a, b))`,
     so transpilation against `restricted_coupling_map()` emits `ecr(66, 67)`,
     `ecr(73, 85)`, and `ecr(84, 85)`. Without mirroring each local `ecr` error
     `(u, v)` onto `(v, u)`, those intra-QPU gates would silently run noiseless.
     Likewise, Q-DICE's nonlocal link error is registered on both `[66, 73]` and
     `[73, 66]` (whereas upstream `build_density_matrix_noise_model()` registers
     only the normalized `[a, b]` direction).

4. **Monte Carlo statevector simulation instead of `density_matrix`**
   - Upstream Q-DICE's examples use `AerSimulator(method="density_matrix")`.
     Because our circuits sit on the 127-qubit `FakeBrisbane` register and sweep
     up to $2^{11} = 2048$ circuits × 200 shots, `run_circuit_experiments.py`
     runs `AerSimulator(method="statevector", noise_model=...)`, which prunes
     unused qubits and samples Monte Carlo trajectories of the same Kraus
     channels.

5. **Bridge-SWAP auditing around `distributed_aware_mapping()` (`map_dqft_circuit`)**
   - Upstream `qdice.distributed_aware_mapping()` passes `restricted_coupling_map()`
     (which includes `(66, 73)`) to Qiskit's monolithic SABRE router
     (`optimization_level=1`). Because SABRE treats `(66, 73)` as an ordinary
     routing edge, it can occasionally swap a qubit across the inter-QPU
     boundary.
   - `map_dqft_circuit()` invokes `distributed_aware_mapping(..., num_iterations=1)`
     across `num_trials` seeds, rejects any illegal cross-boundary gates, and
     strictly prefers layouts whose nonlocal `ecr` count equals the theoretical
     e-bit count (`expected_ebits`). For $n = 2\text{–}9$ (`gate_packed`) and
     $n = 2\text{–}10$ (`naive`), exact e-bit counts are achieved with zero
     bridge SWAPs; at $n \ge 10$ (`gate_packed`), SABRE still inserts
     cross-bridge SWAPs (e.g., 15 vs. 5 bridge `ecr` gates at $n=10$), so
     `map_dqft_circuit()` falls back to minimum `(nonlocal_2q_gates, depth)` and
     logs the exact bridge gate count in `circuit_experiment_results.json`.
