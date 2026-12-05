"""
dqft: Distributed Quantum Fourier Transform circuits and Q-DICE simulation experiments.

This package implements a distributed Quantum Fourier Transform (QFT) that
spans multiple "devices" (partitions of qubits with no direct native
coupling), using cat-entangler / cat-disentangler gadgets built on shared
e-bit (entangled) pairs to teleport controlled-phase operations across
device boundaries.

Reference: distributed QFT construction based on Vernec (2025).
"""

from .benchmarks import (
    build_transpiled_compute_uncompute_batch,
    generate_compute_uncompute_circuits,
    generate_default_benchmark_suite,
)
from .circuit import (
    DIST_QFT_BUILDERS,
    cat_disentangler,
    cat_entangler,
    default_device_size,
    qft_circuit_dist,
    qft_circuit_dist_naive,
)

__all__ = [
    "DIST_QFT_BUILDERS",
    "build_transpiled_compute_uncompute_batch",
    "cat_entangler",
    "cat_disentangler",
    "default_device_size",
    "qft_circuit_dist",
    "qft_circuit_dist_naive",
    "generate_compute_uncompute_circuits",
    "generate_default_benchmark_suite",
]
