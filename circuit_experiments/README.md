# Distributed QFT Circuit Experiments (Q-DICE)

Implementation and Q-DICE emulation of a **distributed Quantum Fourier Transform
(QFT)** spanning two stitched **IonQ Forte Enterprise 1** processors with no
direct qubit coupling between them. Cross-device controlled-phase rotations are
implemented via cat-entangler / cat-disentangler gate teleportation gadgets over
shared entangled ("e-bit") pairs (Vernec, Silver, & Jacobsen,
arXiv:2606.18494v2).

Distributed QPU stitching, boundary-aware layout mapping, and entanglement-mediated
nonlocal interconnect noise modeling are powered by the **Q-DICE** framework
(`qdice-emulator`, Silver, Vernec, & Jacobsen, arXiv:2606.11340).

## Folder layout

```
circuit_experiments/
├── README.md                   # this documentation
├── circuit.py                  # cat-entangler/disentangler primitives + gate-packed & naive dQFT builders
├── benchmarks.py               # compute-uncompute benchmark circuits, native IonQ batches, counts cleaning
├── qdice_adapter.py            # Q-DICE adapter for stitched 2x IonQ Forte Enterprise 1
├── plotting.py                 # experiment & figure plotting helpers (Figs. 15-19 + regime comparison)
├── run_circuit_experiments.py  # run distributed QFT circuit experiments (Figs. 15-19)
├── demos.py                    # ebit / qft / layout demos
├── test_circuits.py            # structural & noiseless smoke tests
├── test_circuit_experiments.py # 2x IonQ Forte Enterprise 1 Q-DICE tests
└── results/                    # circuit experiment results & Figs. 15-19
```

## Setup

All dependencies—including `qdice-emulator` pinned via `[tool.uv.sources]`—are
managed in the root repository's `pyproject.toml`. From the repository root, run:

```bash
uv sync
```

## Usage

Run all commands from the repository root:

```bash
uv run python -m circuit_experiments.demos ebit
uv run python -m circuit_experiments.demos qft
uv run python -m circuit_experiments.demos layout --no-draw
uv run python -m circuit_experiments.run_circuit_experiments                                    # default: Main_et_al (p=0.14)
uv run python -m circuit_experiments.run_circuit_experiments --regimes Main_et_al Pompili_et_al # multi-regime comparison
uv run python -m circuit_experiments.run_circuit_experiments --link-regime none                # local IonQ noise baseline

# Run tests:
uv run pytest circuit_experiments/
```

## How it works

1. **`circuit.py`** — defines the cat-entangler / cat-disentangler primitives
   and builds both gate-packed (`qft_circuit_dist`) and naive
   (`qft_circuit_dist_naive`) distributed QFT circuits.
2. **`benchmarks.py`** — wraps the distributed QFT ($n \ge 2$) in
   compute-uncompute circuits (one per basis input `|x>`) whose ideal noiseless
   output is always the all-zero bitstring, builds native IonQ
   (`rx`, `ry`, `rz`, `rzz`) batches from a single mapped core, and provides
   `clean_counts()` for post-processing.
3. **`qdice_adapter.py`** — provides the IonQ Forte Enterprise 1 glue for Q-DICE:
   - `build_ionq_qpu()` / `stitch_ionq_backend()` construct two 36-qubit
     all-to-all trapped-ion `qdice.QPUBackend`s (`dev0`: `0..35`, `dev1`: `36..71`)
     stitched via `qdice.stitch_qpus()` across photonic link `(0, 36)`.
   - `build_ionq_base_noise_model()` / `build_ionq_qdice_noise_model()` merge
     calibrated intra-QPU noise (99.95% 1Q, 99.6% 2Q `rzz`, 99.61% SPAM,
     $T_1 = 10\,\text{s}$, $T_2 = 1\,\text{s}$) with Q-DICE's
     entanglement-mediated link channels (`Main_et_al`, `Pompili_et_al`, etc.).
   - `map_dqft_circuit()` maps circuits via `qdice.distributed_aware_mapping()`
     while auditing for partition compliance and exact e-bit counts.
4. **`run_circuit_experiments.py` / `plotting.py`** — sweeps QFT size
   $n = 2, 3, \dots$ until average fidelity drops below 1% and generates
   Figures 15–19 plus a cross-regime comparison plot into `results/`.

## Divergences & Extensions from Upstream Q-DICE

The upstream `qdice-emulator` package (`MSRG/Q-DICE`) focuses on core
slicing/stitching, nonlocal link Kraus channels, and boundary-aware mapping,
intentionally leaving vendor SDK integration as an extension point:

1. **IonQ Forte Enterprise 1 stitching (`build_ionq_qpu` / `stitch_ionq_backend`)**
   - Upstream Q-DICE provides a framework-agnostic `QPUBackend` dataclass with
     no built-in IonQ loader. `build_ionq_qpu()` + `stitch_ionq_backend()`
     construct and stitch two 36-qubit all-to-all IonQ Forte Enterprise 1 QPUs
     via `qdice.stitch_qpus()`.

2. **Hybrid intra-QPU + nonlocal noise model (`build_ionq_qdice_noise_model`)**
   - Upstream `qdice.build_density_matrix_noise_model()` starts from an empty
     `NoiseModel()` and injects errors *only* on nonlocal edges. By default,
     `build_ionq_qdice_noise_model()` attaches calibrated IonQ thermal +
     depolarizing + SPAM errors (`build_ionq_base_noise_model()`) and replaces
     the nonlocal `rzz` error on `(0, 36)` (in both directions) with Q-DICE's
     `entanglement_link_kraus()` channel. Pass `--link-only` to disable local
     noise and delegate directly to `qdice.build_density_matrix_noise_model()`.

3. **Monte Carlo statevector simulation instead of `density_matrix`**
   - Upstream Q-DICE's examples use `AerSimulator(method="density_matrix")`.
     Because our circuits sit on a 72-qubit register and sweep up to
     $2^{11} = 2048$ circuits × 200 shots, `run_circuit_experiments.py` uses
     `AerSimulator(method="statevector", noise_model=...)`, which prunes unused
     qubits and samples Monte Carlo trajectories of the same Kraus channels.

4. **Bridge-SWAP auditing around `distributed_aware_mapping()` (`map_dqft_circuit`)**
   - `map_dqft_circuit()` invokes `distributed_aware_mapping(..., num_iterations=1)`
     across `num_trials` seeds, rejects any illegal cross-boundary gates, and
     strictly prefers layouts whose nonlocal `rzz` count equals the theoretical
     e-bit count (`expected_ebits`), logging bridge gate counts in
     `circuit_experiment_results.json`.
