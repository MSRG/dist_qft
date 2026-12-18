"""Partitioner wrappers, baseline loaders, and mechanism analysis helpers."""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from disqco.circuit_extraction.circuit_extractor import PartitionedCircuitExtractor
from disqco.graphs.GCP_hypergraph import QuantumCircuitHyperGraph
from disqco.graphs.quantum_network import QuantumNetwork
from disqco.parti.fgp.fgp_roee import main_algorithm as fgp_algorithm
from disqco.parti.fgp.fgp_roee import set_initial_partition_fgp
from disqco.parti.FM.FM_methods import set_initial_partitions
from disqco.parti.FM.multilevel_FM import MLFM_recursive
from disqco.parti.genetic.genetic_algorithm_original import Genetic_Partitioning
from pytket.circuit import Circuit as PytketCircuit
from pytket_dqc_cpp.allocators import Annealing, HypergraphPartitioning
from pytket_dqc_cpp.allocators import Random as RandomAllocator
from pytket_dqc_cpp.distributors import PartitioningHeterogeneousEmbedding
from pytket_dqc_cpp.networks import NISQNetwork
from pytket_dqc_cpp.refiners import (
    DetachedGates,
    EagerHTypeMerge,
    IntertwinedDTypeMerge,
    NeighbouringDTypeMerge,
    RepeatRefiner,
    SequenceRefiner,
    VertexCover,
)
from pytket_dqc_cpp.utils import ebit_cost
from qiskit import QuantumCircuit as QiskitCircuit
from qiskit import transpile

from .circuits import SEED

METHODS = (
    "GCP-S",
    "GCP-E",
    "FGP-rOEE",
    "MLFM_R",
    "PYTKET_PE",
    "PYTKET_PHE",
    "PYTKET_AESD",
)

FRAMEWORK_OF = {
    "GCP-S": "disqco",
    "GCP-E": "disqco",
    "FGP-rOEE": "disqco",
    "MLFM_R": "disqco",
    "PYTKET_PE": "pytket",
    "PYTKET_PHE": "pytket",
    "PYTKET_AESD": "pytket",
}

RESULT_FILENAMES = {
    "GCP-S": "results-data-gcp-s.txt",
    "GCP-E": "results-data-gcp-e.txt",
    "FGP-rOEE": "results-data-fgp-roee.txt",
    "MLFM_R": "results-data-mlfm-r.txt",
    "PYTKET_PE": "results-data-pytket-pe.txt",
    "PYTKET_PHE": "results-data-pytket-phe.txt",
    "PYTKET_AESD": "results-data-pytket-aesd.txt",
}


def _count_colocated_pairs(assignment_layer: list[int], num_qubits: int) -> int:
    """Count mirror qubit pairs (i, n-1-i) placed on the same QPU."""
    return sum(
        1
        for i in range(num_qubits // 2)
        if int(assignment_layer[i]) == int(assignment_layer[num_qubits - 1 - i])
    )


def compute_extra_swap_cost(
    placement_final: list[int], num_qubits: int
) -> tuple[int, int]:
    """Compute (cross_qpu_swap_pairs, extra_swap_ebits) for an ending QFT SWAP layer.

    Each mirror SWAP pair (i, n - 1 - i) whose two qubits reside on different QPUs
    at the end of partitioning incurs +2 e-bits (bidirectional state teleportation).
    """
    cross_qpu_swaps = sum(
        1
        for i in range(num_qubits // 2)
        if int(placement_final[i]) != int(placement_final[num_qubits - 1 - i])
    )
    return cross_qpu_swaps, 2 * cross_qpu_swaps


def _analyze_disqco_hypergraph_merging(
    graph: QuantumCircuitHyperGraph, num_qubits: int
) -> dict[str, Any]:
    """Count grouped hyperedges in DisQCO that span both core QFT and SWAP gates."""
    core_2q = num_qubits * (num_qubits - 1) // 2
    two_q_seen = 0
    core_2q_ids: set[tuple[int, int, int]] = set()
    swap_2q_ids: set[tuple[int, int, int]] = set()
    merged_groups = 0
    total_groups = 0

    for l_idx in sorted(graph.layers.keys()):
        for gate in graph.layers[l_idx]:
            if gate.get("type") == "two-qubit":
                q0, q1 = gate["qargs"]
                sig = (l_idx, min(q0, q1), max(q0, q1))
                if two_q_seen < core_2q:
                    core_2q_ids.add(sig)
                else:
                    swap_2q_ids.add(sig)
                two_q_seen += 1
            elif gate.get("type") == "group":
                total_groups += 1
                has_core = False
                has_swap = False
                for sg in gate.get("sub-gates", []):
                    if sg.get("type") == "two-qubit":
                        if two_q_seen < core_2q:
                            has_core = True
                        else:
                            has_swap = True
                        two_q_seen += 1
                if has_core and has_swap:
                    merged_groups += 1

    return {
        "total_groups": total_groups,
        "merged_qft_swap_groups": merged_groups,
    }


def _analyze_pytket_distribution(dist: Any, num_qubits: int) -> dict[str, Any]:
    """Extract qubit placement, mirror-pair co-location, and QFT+SWAP hyperedge merging."""
    placement = {q: int(dist.placement.placement[q]) for q in range(num_qubits)}
    colocated = sum(
        1
        for i in range(num_qubits // 2)
        if placement[i] == placement[num_qubits - 1 - i]
    )
    core_end_vertex = num_qubits + (num_qubits * (num_qubits - 1) // 2)

    merged_qft_swap_hyperedges = 0
    nonlocal_swap_gates = 0
    local_swap_gates = 0
    for cmd_dict in dist.circuit._commands:
        if cmd_dict.get("type") == "distributed gate":
            v = cmd_dict["vertex"]
            if v >= core_end_vertex:
                q0, q1 = [q.index[0] for q in cmd_dict["command"].qubits]
                if placement[q0] == placement[q1]:
                    local_swap_gates += 1
                else:
                    nonlocal_swap_gates += 1

    for hedge in dist.circuit.hyperedge_list:
        gate_verts = [v for v in hedge.vertices if v >= num_qubits]
        has_core = any(v < core_end_vertex for v in gate_verts)
        has_swap = any(v >= core_end_vertex for v in gate_verts)
        if has_core and has_swap:
            merged_qft_swap_hyperedges += 1

    return {
        "placement_init": [placement[q] for q in range(num_qubits)],
        "placement_final": [placement[q] for q in range(num_qubits)],
        "colocated_swap_pairs": colocated,
        "colocated_swap_pairs_init": colocated,
        "colocated_swap_pairs_final": colocated,
        "total_swap_pairs": num_qubits // 2,
        "swap_colocation_frac": colocated / (num_qubits // 2),
        "merged_qft_swap_hyperedges": merged_qft_swap_hyperedges,
        "local_swap_2q_gates": local_swap_gates,
        "nonlocal_swap_2q_gates": nonlocal_swap_gates,
    }


def _run_gcp(
    circuit: QiskitCircuit,
    qpu_sizes: list[int],
    num_partitions: int,
    gate_packing: bool,
    seed: int,
) -> dict[str, Any]:
    start = time.time()
    genetic_partitioner = Genetic_Partitioning(
        circuit, qpu_sizes, gate_packing=gate_packing
    )
    population, max_over_time = genetic_partitioner.run(
        pop_size=100,
        num_generations=100,
        mutation_rate=0.9,
        multi_process=False,
        search_method=True,
        search_number=100,
        log=False,
    )
    duration = time.time() - start
    cost = int(max_over_time[-1])
    assignment = population[0][0]
    num_qubits = circuit.num_qubits
    graph = QuantumCircuitHyperGraph(
        circuit, group_gates=gate_packing, anti_diag=True, map_circuit=True
    )
    layer_assign = [[int(x) for x in layer[:num_qubits]] for layer in assignment]
    final_placement = layer_assign[-1]
    start = time.time()
    extract_status = "ok"
    cost_post: int | None = None
    extractor_err = ""
    try:
        extractor = PartitionedCircuitExtractor(
            graph=graph,
            partition_assignment=layer_assign,
            qpu_info=qpu_sizes,
            comm_info=[2] * num_partitions,
        )
        final_circuit = extractor.extract_partitioned_circuit()
        final_placement = [int(x) for x in extractor.current_assignment[:num_qubits]]
        duration_fixing = time.time() - start
        partitioned_circuit_opt_epr = transpile(
            final_circuit, basis_gates=["cp", "u", "EPR"], seed_transpiler=seed
        )
        cost_post = int(partitioned_circuit_opt_epr.count_ops().get("EPR", 0))
    except Exception as exc:
        duration_fixing = time.time() - start
        extract_status = "extractor_error"
        extractor_err = f"{type(exc).__name__}: {exc}"

    merge_info = _analyze_disqco_hypergraph_merging(graph, num_qubits)
    coloc_init = _count_colocated_pairs(layer_assign[0], num_qubits)
    coloc_final = _count_colocated_pairs(final_placement, num_qubits)
    return {
        "cost_pre": cost,
        "cost_post": cost_post,
        "duration": duration,
        "duration_fixing": duration_fixing,
        "detached_count": 0,
        "extract_status": extract_status,
        "metadata": {
            "placement_init": layer_assign[0],
            "placement_final": final_placement,
            "colocated_swap_pairs": coloc_final,
            "colocated_swap_pairs_init": coloc_init,
            "colocated_swap_pairs_final": coloc_final,
            "total_swap_pairs": num_qubits // 2,
            "swap_colocation_frac": coloc_final / (num_qubits // 2),
            "merged_qft_swap_hyperedges": merge_info["merged_qft_swap_groups"],
            "total_groups": merge_info["total_groups"],
            "extractor_error": extractor_err,
        },
    }


def _run_fgp(
    circuit: QiskitCircuit,
    qpu_sizes: list[int],
    num_partitions: int,
) -> dict[str, Any]:
    start = time.time()
    initial_partition = set_initial_partition_fgp(
        qpu_info=qpu_sizes, num_partitions=num_partitions
    )
    partition, cost, mapping = fgp_algorithm(
        circuit=circuit,
        qpu_info=qpu_sizes,
        initial_partition=initial_partition,
        remove_singles=False,
        choose_initial=True,
    )
    duration = time.time() - start
    num_qubits = circuit.num_qubits
    layer_init = [int(x) for x in partition[0][:num_qubits]]
    layer_final = [int(x) for x in partition[-1][:num_qubits]]
    coloc_init = _count_colocated_pairs(layer_init, num_qubits)
    coloc_final = _count_colocated_pairs(layer_final, num_qubits)
    return {
        "cost_pre": int(cost),
        "cost_post": int(cost),
        "duration": duration,
        "duration_fixing": 0.0,
        "detached_count": 0,
        "extract_status": "ok",
        "metadata": {
            "placement_init": layer_init,
            "placement_final": layer_final,
            "colocated_swap_pairs": coloc_final,
            "colocated_swap_pairs_init": coloc_init,
            "colocated_swap_pairs_final": coloc_final,
            "total_swap_pairs": num_qubits // 2,
            "swap_colocation_frac": coloc_final / (num_qubits // 2),
            "merged_qft_swap_hyperedges": 0,
        },
    }


def _run_mlfm_r(
    circuit: QiskitCircuit,
    qpu_sizes: list[int],
    num_partitions: int,
    seed: int,
) -> dict[str, Any]:
    quantum_network = QuantumNetwork(qpu_sizes)
    num_qubits = circuit.num_qubits
    depth = circuit.depth()
    start = time.time()
    assignment = set_initial_partitions(quantum_network, num_qubits, depth)
    graph = QuantumCircuitHyperGraph(
        circuit, group_gates=True, anti_diag=True, map_circuit=True
    )
    assignment_list_mlfmr, cost_list_mlfmr, _ = MLFM_recursive(
        graph,
        assignment,
        qpu_sizes,
        limit=num_qubits,
        log=False,
    )
    duration = time.time() - start
    cost = int(min(cost_list_mlfmr))
    best_assignment = assignment_list_mlfmr[int(np.argmin(cost_list_mlfmr))]
    layer_assign = [[int(x) for x in layer[:num_qubits]] for layer in best_assignment]
    final_placement = layer_assign[-1]
    start = time.time()
    extract_status = "ok"
    cost_post: int | None = None
    extractor_err = ""
    try:
        extractor = PartitionedCircuitExtractor(
            graph=graph,
            partition_assignment=best_assignment,
            qpu_info=qpu_sizes,
            comm_info=[2] * num_partitions,
        )
        final_circuit = extractor.extract_partitioned_circuit()
        final_placement = [int(x) for x in extractor.current_assignment[:num_qubits]]
        duration_fixing = time.time() - start
        partitioned_circuit_opt_epr = transpile(
            final_circuit, basis_gates=["cp", "u", "EPR"], seed_transpiler=seed
        )
        cost_post = int(partitioned_circuit_opt_epr.count_ops().get("EPR", 0))
    except Exception as exc:
        duration_fixing = time.time() - start
        extract_status = "extractor_error"
        extractor_err = f"{type(exc).__name__}: {exc}"

    merge_info = _analyze_disqco_hypergraph_merging(graph, num_qubits)
    coloc_init = _count_colocated_pairs(layer_assign[0], num_qubits)
    coloc_final = _count_colocated_pairs(final_placement, num_qubits)
    return {
        "cost_pre": cost,
        "cost_post": cost_post,
        "duration": duration,
        "duration_fixing": duration_fixing,
        "detached_count": 0,
        "extract_status": extract_status,
        "metadata": {
            "placement_init": layer_assign[0],
            "placement_final": final_placement,
            "colocated_swap_pairs": coloc_final,
            "colocated_swap_pairs_init": coloc_init,
            "colocated_swap_pairs_final": coloc_final,
            "total_swap_pairs": num_qubits // 2,
            "swap_colocation_frac": coloc_final / (num_qubits // 2),
            "merged_qft_swap_hyperedges": merge_info["merged_qft_swap_groups"],
            "total_groups": merge_info["total_groups"],
            "extractor_error": extractor_err,
        },
    }


def _build_nisq_network(qpu_sizes: list[int]) -> NISQNetwork:
    num_partitions = len(qpu_sizes)
    qpu_indices = list(range(num_partitions))
    qpu_cum_sizes = [0] + list(np.cumsum(qpu_sizes))
    qpu_qubits_ranges = [
        range(start, stop) for start, stop in zip(qpu_cum_sizes, qpu_cum_sizes[1:])
    ]
    return NISQNetwork(
        server_coupling=list(itertools.product(qpu_indices, qpu_indices)),
        server_qubits={
            qpu_idx: list(qubits_range)
            for qpu_idx, qubits_range in enumerate(qpu_qubits_ranges)
        },
        server_ebit_mem={qpu_idx: 2 for qpu_idx in qpu_indices},
    )


def _distribute_pytket(
    method: str, circuit: PytketCircuit, qpu_sizes: list[int], seed: int
) -> tuple[Any, float]:
    network = _build_nisq_network(qpu_sizes)
    start = time.time()
    if method == "PYTKET_PE":
        distribution = HypergraphPartitioning().allocate(circuit, network, seed=seed)
        refiner = RepeatRefiner(EagerHTypeMerge())
        refiner.refine(distribution)
    elif method == "PYTKET_PHE":
        distribution = PartitioningHeterogeneousEmbedding().distribute(
            circuit, network, seed=seed
        )
    elif method == "PYTKET_AESD":
        class SeededRandomAllocator(RandomAllocator):
            def __init__(self) -> None:
                self.random_allocator = RandomAllocator()

            def allocate(self, circ, net, **kwargs):
                return self.random_allocator.allocate(circ, net, seed=seed, **kwargs)

        distribution = Annealing().allocate(
            circuit,
            network,
            seed=seed,
            initial_place_method=SeededRandomAllocator(),
        )
        VertexCover().refine(distribution)
        refiner_list = [NeighbouringDTypeMerge(), IntertwinedDTypeMerge()]
        RepeatRefiner(SequenceRefiner(refiner_list)).refine(distribution)
        DetachedGates().refine(distribution, seed=seed)
    else:
        raise ValueError(f"Unknown pytket method: {method}")
    duration = time.time() - start
    return distribution, duration


def _pytket_worker(
    method: str,
    circ_dict: dict[str, Any],
    qpu_sizes: list[int],
    seed: int,
    queue: Any,
) -> None:
    """Spawned worker that sends pre-extraction metrics immediately, then attempts extraction."""
    random.seed(seed)
    np.random.seed(seed)
    tk_circ = PytketCircuit.from_dict(circ_dict)
    t0 = time.time()
    try:
        dist, duration = _distribute_pytket(method, tk_circ, qpu_sizes, seed)
    except Exception as exc:
        queue.put(
            (
                "error",
                {
                    "duration": time.time() - t0,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        )
        return
    cost_pre = int(dist.cost())
    detached_count = int(dist.detached_gate_count())
    metadata = _analyze_pytket_distribution(dist, tk_circ.n_qubits)
    queue.put(
        (
            "pre",
            {
                "cost_pre": cost_pre,
                "duration": duration,
                "detached_count": detached_count,
                "metadata": metadata,
            },
        )
    )
    start_fix = time.time()
    try:
        distributed_circuit = dist.to_pytket_circuit(allow_update=True)
        duration_fixing = time.time() - start_fix
        cost_post = int(ebit_cost(distributed_circuit))
        queue.put(
            (
                "post",
                {
                    "cost_post": cost_post,
                    "duration_fixing": duration_fixing,
                },
            )
        )
    except Exception as exc:
        queue.put(
            (
                "post_error",
                {
                    "duration_fixing": time.time() - start_fix,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        )


def _run_pytket(
    method: str,
    circuit: PytketCircuit,
    qpu_sizes: list[int],
    seed: int,
    extract_timeout: float | None,
) -> dict[str, Any]:
    if extract_timeout is None:
        t0 = time.time()
        try:
            dist, duration = _distribute_pytket(method, circuit, qpu_sizes, seed)
        except Exception as exc:
            return {
                "cost_pre": None,
                "cost_post": None,
                "duration": time.time() - t0,
                "duration_fixing": 0.0,
                "detached_count": 0,
                "extract_status": "partitioner_error",
                "metadata": {
                    "total_swap_pairs": circuit.n_qubits // 2,
                    "partitioner_error": f"{type(exc).__name__}: {exc}",
                },
            }
        cost_pre = int(dist.cost())
        detached_count = int(dist.detached_gate_count())
        metadata = _analyze_pytket_distribution(dist, circuit.n_qubits)
        start_fix = time.time()
        try:
            distributed_circuit = dist.to_pytket_circuit(allow_update=True)
            duration_fixing = time.time() - start_fix
            cost_post = int(ebit_cost(distributed_circuit))
            extract_status = "ok"
        except Exception as exc:
            duration_fixing = time.time() - start_fix
            cost_post = None
            extract_status = "extractor_error"
            metadata["extractor_error"] = f"{type(exc).__name__}: {exc}"
        return {
            "cost_pre": cost_pre,
            "cost_post": cost_post,
            "duration": duration,
            "duration_fixing": duration_fixing,
            "detached_count": detached_count,
            "extract_status": extract_status,
            "metadata": metadata,
        }

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_pytket_worker,
        args=(method, circuit.to_dict(), qpu_sizes, seed, queue),
    )
    proc.start()

    pre_data: dict[str, Any] | None = None
    post_data: dict[str, Any] | None = None
    part_err: dict[str, Any] | None = None
    post_err: dict[str, Any] | None = None

    # Wait up to 300s for partitioning itself (fast, <20s even at n=48), then extract_timeout for extraction
    deadline_pre = time.time() + 300.0
    while pre_data is None and part_err is None and time.time() < deadline_pre:
        try:
            tag, payload = queue.get(timeout=0.2)
            if tag == "pre":
                pre_data = payload
                break
            if tag == "error":
                part_err = payload
                break
        except Exception:
            if not proc.is_alive():
                break

    if part_err is not None:
        proc.join()
        return {
            "cost_pre": None,
            "cost_post": None,
            "duration": part_err["duration"],
            "duration_fixing": 0.0,
            "detached_count": 0,
            "extract_status": "partitioner_error",
            "metadata": {
                "total_swap_pairs": circuit.n_qubits // 2,
                "partitioner_error": part_err["error"],
            },
        }

    if pre_data is None:
        proc.kill()
        proc.join()
        raise RuntimeError(f"Worker failed before pre-extraction for {method}")

    deadline_post = time.time() + extract_timeout
    while post_data is None and post_err is None and time.time() < deadline_post:
        try:
            tag, payload = queue.get(timeout=0.2)
            if tag == "post":
                post_data = payload
                break
            if tag == "post_error":
                post_err = payload
                break
        except Exception:
            if not proc.is_alive():
                break

    if post_err is not None:
        proc.join()
        meta = dict(pre_data["metadata"])
        meta["extractor_error"] = post_err["error"]
        return {
            "cost_pre": pre_data["cost_pre"],
            "cost_post": None,
            "duration": pre_data["duration"],
            "duration_fixing": post_err["duration_fixing"],
            "detached_count": pre_data["detached_count"],
            "extract_status": "extractor_error",
            "metadata": meta,
        }

    if post_data is None:
        proc.kill()
        proc.join()
        return {
            "cost_pre": pre_data["cost_pre"],
            "cost_post": None,
            "duration": pre_data["duration"],
            "duration_fixing": float(extract_timeout),
            "detached_count": pre_data["detached_count"],
            "extract_status": "timeout",
            "metadata": pre_data["metadata"],
        }

    proc.join()
    return {
        "cost_pre": pre_data["cost_pre"],
        "cost_post": post_data["cost_post"],
        "duration": pre_data["duration"],
        "duration_fixing": post_data["duration_fixing"],
        "detached_count": pre_data["detached_count"],
        "extract_status": "ok",
        "metadata": pre_data["metadata"],
    }


def run_partitioner(
    method: str,
    qc_disqco: QiskitCircuit,
    tk_pytket: PytketCircuit,
    qpu_sizes: list[int],
    seed: int = SEED,
    extract_timeout: float | None = None,
) -> dict[str, Any]:
    """Run one partitioner deterministically on the provided Qiskit/Pytket circuit pair.

    In addition to pre/post e-bit costs, attaches the final qubit-to-QPU readout
    (``placement_final``) and the added cost of appending a final QFT SWAP layer
    (``extra_swap_ebits = 2 * cross_qpu_swap_pairs``) plus ``cost_{pre,post}_plus_extra``.
    """
    random.seed(seed)
    np.random.seed(seed)
    num_partitions = len(qpu_sizes)

    if method == "GCP-S":
        res = _run_gcp(qc_disqco, qpu_sizes, num_partitions, gate_packing=False, seed=seed)
    elif method == "GCP-E":
        res = _run_gcp(qc_disqco, qpu_sizes, num_partitions, gate_packing=True, seed=seed)
    elif method == "FGP-rOEE":
        res = _run_fgp(qc_disqco, qpu_sizes, num_partitions)
    elif method == "MLFM_R":
        res = _run_mlfm_r(qc_disqco, qpu_sizes, num_partitions, seed=seed)
    elif method in ("PYTKET_PE", "PYTKET_PHE", "PYTKET_AESD"):
        res = _run_pytket(method, tk_pytket, qpu_sizes, seed=seed, extract_timeout=extract_timeout)
    else:
        raise ValueError(f"Unknown method: {method}")

    meta = res.setdefault("metadata", {})
    placement_final = meta.get("placement_final")
    num_qubits = qc_disqco.num_qubits
    if placement_final is not None and len(placement_final) == num_qubits:
        final_layout = [int(x) for x in placement_final]
        cross_qpu_swaps, extra_swap_ebits = compute_extra_swap_cost(
            final_layout, num_qubits
        )
        meta["placement_final"] = final_layout
        meta["cross_qpu_swap_pairs"] = cross_qpu_swaps
        meta["extra_swap_ebits"] = extra_swap_ebits
        res["placement_final"] = final_layout
        res["cross_qpu_swap_pairs"] = cross_qpu_swaps
        res["extra_swap_ebits"] = extra_swap_ebits
        res["cost_pre_plus_extra"] = (
            res["cost_pre"] + extra_swap_ebits if res["cost_pre"] is not None else None
        )
        res["cost_post_plus_extra"] = (
            res["cost_post"] + extra_swap_ebits if res["cost_post"] is not None else None
        )
    else:
        meta.setdefault("cross_qpu_swap_pairs", None)
        meta.setdefault("extra_swap_ebits", None)
        res["placement_final"] = None
        res["cross_qpu_swap_pairs"] = None
        res["extra_swap_ebits"] = None
        res["cost_pre_plus_extra"] = None
        res["cost_post_plus_extra"] = None
    return res


def analytical_gate_packed_noncore(qpu_sizes: list[int]) -> int:
    """Analytical core GATE_PACKED + floor(n/2)."""
    n = sum(qpu_sizes)
    sizes = sorted(qpu_sizes)
    core = sum(k * s for k, s in enumerate(sizes))
    return core + (n // 2)


def analytical_detached_gate_noncore(qpu_sizes: list[int]) -> int:
    """Analytical core DETACHED_GATE + floor(n/2)."""
    n = sum(qpu_sizes)
    sizes = sorted(qpu_sizes)
    core = 2 * sum(sizes[:-3])
    if len(sizes) > 2:
        core += sizes[-3]
    if len(sizes) > 1:
        core += sizes[-2]
    return core + (n // 2)


def analytical_linear_topology(qpu_sizes: list[int]) -> int:
    """Analytical non-core linear topology formula."""
    m = len(qpu_sizes)
    return sum(2 * (m - k) * size for k, size in enumerate(sorted(qpu_sizes)[:-1], start=1))


def analytical_two_phase(qpu_sizes: list[int]) -> tuple[int, int]:
    """Analytical non-core two-phase (lower, upper) bounds."""
    m = len(qpu_sizes)
    n = sum(qpu_sizes)
    if len(set(qpu_sizes)) == 1:
        cost = (n * m - qpu_sizes[0] * (m % 2)) // 2
        return cost, cost
    sizes = sorted(qpu_sizes, reverse=True)
    first_phase = sum(k * size for k, size in enumerate(sizes))
    max_qpu = sizes[0]
    return first_phase + (n - max_qpu + 1) // 2, first_phase + n // 2


def _parse_results_file(filepath: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    with filepath.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("qpu_size="):
                if cur:
                    rows.append(cur)
                parts = dict(p.strip().split("=") for p in line.split(","))
                cur = {
                    "qpu_size": int(parts["qpu_size"]),
                    "num_qubits": int(parts["num_qubits"]),
                    "num_partitions": int(parts["num_partitions"]),
                }
            elif line.startswith("Min e-bit count:"):
                cur["core_pre"] = int(line.split(":")[1].strip())
            elif line.startswith("Post-extraction e-bit count:"):
                cur["core_post"] = int(line.split(":")[1].strip())
            elif line.startswith("Time taken for"):
                cur["core_time"] = float(line.split(":")[1].split()[0].strip())
            elif line.startswith("Time_fixing taken for"):
                cur["core_time_fixing"] = float(line.split(":")[1].split()[0].strip())
    if cur:
        rows.append(cur)
    return rows


def load_core_baselines(
    repo_root: Path,
) -> dict[tuple[str, int, int, str], dict[str, Any]]:
    """Load core baseline results from partitioner_experiments/results_few_qpus/ and results_many_qpus/."""
    baselines: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    part_dir = repo_root / "partitioner_experiments" if (repo_root / "partitioner_experiments").is_dir() else repo_root
    for method, fname in RESULT_FILENAMES.items():
        for m in (2, 4):
            fpath = part_dir / "results_few_qpus" / f"{m}_qpus" / fname
            for row in _parse_results_file(fpath):
                key = ("few_qpus", row["num_partitions"], row["num_qubits"], method)
                baselines[key] = row
        fpath_many = part_dir / "results_many_qpus" / fname
        for row in _parse_results_file(fpath_many):
            key = ("many_qpus", row["num_partitions"], row["num_qubits"], method)
            baselines[key] = row
    return baselines
