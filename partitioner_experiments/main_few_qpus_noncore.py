import itertools
import logging
import random
import time
from pathlib import Path

import numpy as np
from disqco.circuit_extraction.circuit_extractor import \
    PartitionedCircuitExtractor
from disqco.graphs.GCP_hypergraph import QuantumCircuitHyperGraph
from disqco.graphs.quantum_network import QuantumNetwork
from disqco.parti.fgp.fgp_roee import main_algorithm as fgp_algorithm
from disqco.parti.fgp.fgp_roee import set_initial_partition_fgp
from disqco.parti.FM.FM_methods import set_initial_partitions
from disqco.parti.FM.multilevel_FM import MLFM_recursive
from disqco.parti.genetic.genetic_algorithm_original import \
    Genetic_Partitioning
from pytket import OpType
from pytket.circuit import Circuit as PytketCircuit
from pytket.extensions.qiskit import qiskit_to_tk
from pytket.passes import SquashCustom
from pytket_dqc_cpp.allocators import Annealing, HypergraphPartitioning
from pytket_dqc_cpp.allocators import Random as RandomAllocator
from pytket_dqc_cpp.distributors import (Distributor,
                                         PartitioningHeterogeneousEmbedding)
from pytket_dqc_cpp.networks import NISQNetwork
from pytket_dqc_cpp.refiners import (DetachedGates, EagerHTypeMerge,
                                     IntertwinedDTypeMerge, NeighbouringDTypeMerge,
                                     RepeatRefiner, SequenceRefiner, VertexCover)
from pytket_dqc_cpp.utils import DQCPass, ebit_cost
from pytket_dqc_cpp.utils.gateset import dqc_1_qubit, tk1_to_euler
from qiskit import QuantumCircuit as QiskitCircuit
from qiskit import transpile
from qiskit.circuit.library import QFT
from qiskit.transpiler.passes import ElidePermutations
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

SEEDS = [56426435, 123456, 987654, 246810, 135791]


def get_QFT_circuit_qiskit(num_qubits, seed=SEEDS[0]):
    circ = QiskitCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):    
        # disqco circuit extraction only works for u gates
        circ.u(np.pi/2, 0, np.pi, num_qubits-1-i) # h gate
        for j in range(i + 1, num_qubits):
            circ.cp(np.pi / 2 ** (j - i), num_qubits-1-i, num_qubits-1-j)
    for i in range(num_qubits // 2):
        circ.swap(num_qubits - 1 - i, i)
    pm = generate_preset_pass_manager(
        optimization_level=3,
        basis_gates=['u', 'cp'],
        approximation_degree=1.0,
        seed_transpiler=seed,
    )
    for stage_name in pm.stages:
        stage = getattr(pm, stage_name)
        if stage is None:
            continue
        new_tasks = []
        for task in stage._tasks:
            if isinstance(task, list):
                filtered = [p for p in task if not isinstance(p, ElidePermutations)]
                if filtered:
                    new_tasks.append(filtered)
            elif not isinstance(task, ElidePermutations):
                new_tasks.append(task)
        stage._tasks = new_tasks
    return pm.run(circ)

def get_QFT_circuit_pytket(num_qubits, seed=None):
    circ = PytketCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):
        circ.H(num_qubits-1-i)
        for j in range(i + 1, num_qubits):
            circ.CU1(1 / 2 ** (j - i), num_qubits-1-i, num_qubits-1-j)
    for i in range(num_qubits // 2):
        circ.SWAP(i, num_qubits - 1 - i)

    swap_tmpl = PytketCircuit(2)
    swap_tmpl.SWAP(0, 1)
    DQCPass().apply(swap_tmpl)
    swap_cmds = swap_tmpl.get_commands()

    out = PytketCircuit(circ.n_qubits, name=circ.name)
    num_swaps = 0
    for cmd in circ.get_commands():
        if cmd.op.type == OpType.SWAP:
            num_swaps += 1
            q0, q1 = cmd.qubits
            qmap = {swap_tmpl.qubits[0]: q0, swap_tmpl.qubits[1]: q1}
            for sc in swap_cmds:
                out.add_gate(sc.op, [qmap[q] for q in sc.qubits])
        else:
            out.add_gate(cmd.op, cmd.qubits)
    out.add_phase(circ.phase + swap_tmpl.phase * num_swaps)
    SquashCustom(dqc_1_qubit, tk1_to_euler).apply(out)

    clean = PytketCircuit(out.n_qubits, name=out.name)
    for cmd in out.get_commands():
        if cmd.op.type == OpType.Rz:
            angle = float(cmd.op.params[0]) % 2.0
            if np.isclose(angle, 0.0, atol=1e-12) or np.isclose(angle, 2.0, atol=1e-12):
                continue
        clean.add_gate(cmd.op, cmd.qubits)
    clean.add_phase(out.phase)
    return clean


def _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing, seed):
    start = time.time()
    genetic_partitioner = Genetic_Partitioning(circuit, qpu_sizes, gate_packing=gate_packing)
    population, max_over_time = genetic_partitioner.run(
        pop_size=100,
        num_generations=100,
        mutation_rate=0.9, 
        multi_process=False, 
        search_method=True, 
        search_number=100, 
        log=False
    )
    stop = time.time()
    duration = stop - start
    cost = max_over_time[-1]
    assignment = population[0][0]
    num_qubits = circuit.num_qubits
    layer_assign = [layer[:num_qubits] for layer in assignment]
    final_layout = assignment[-1][:num_qubits].tolist()
    graph = QuantumCircuitHyperGraph(circuit, group_gates=gate_packing, anti_diag=True, map_circuit=True)
    start = time.time()
    try:
        extractor = PartitionedCircuitExtractor(graph=graph,
                                                partition_assignment=layer_assign,
                                                qpu_info=qpu_sizes,
                                                comm_info=[2]*num_partitions)
        final_circuit = extractor.extract_partitioned_circuit()
        final_layout = extractor.current_assignment[:num_qubits].tolist()
        duration_fixing = time.time() - start
        partitioned_circuit_opt_EPR = transpile(final_circuit, basis_gates=['cp', 'u', 'EPR'], seed_transpiler=seed)
        cost_post = partitioned_circuit_opt_EPR.count_ops().get('EPR', 0)
    except Exception as exc:
        duration_fixing = time.time() - start
        logging.warning("GCP circuit extraction failed: %s", exc)
        cost_post = None
    return cost, cost_post, duration, duration_fixing, 0, final_layout

def test_GCP_S(circuit, qpu_sizes, num_partitions, seed):
    return _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing=False, seed=seed)

def test_GCP_E(circuit, qpu_sizes, num_partitions, seed):
    return _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing=True, seed=seed)

def test_FGP(circuit, qpu_sizes, num_partitions, seed):
    start = time.time()
    initial_partition = set_initial_partition_fgp(qpu_info=qpu_sizes, num_partitions=num_partitions)
    partition, cost, mapping = fgp_algorithm(circuit=circuit, 
                                              qpu_info=qpu_sizes,
                                              initial_partition=initial_partition,
                                              remove_singles=False,
                                              choose_initial=True)
    stop = time.time()
    duration = stop - start
    duration_fixing = 0
    final_layout = partition[-1][:circuit.num_qubits].tolist()
    # No circuit extraction is performed, so there is no separate
    # post-extraction cost: the partitioning cost is used for both.
    return cost, cost, duration, duration_fixing, 0, final_layout

def test_MLFM_R(circuit, qpu_sizes, num_partitions, seed):
    quantum_network = QuantumNetwork(qpu_sizes)
    num_qubits = circuit.num_qubits
    depth = circuit.depth()
    start = time.time()
    assignment = set_initial_partitions(quantum_network, num_qubits, depth)
    graph = QuantumCircuitHyperGraph(circuit, group_gates=True, anti_diag=True, map_circuit=True)
    assignment_list_MLFMR, cost_list_MLFMR, _ = MLFM_recursive(graph,
                                            assignment,  
                                            qpu_sizes,
                                            limit=num_qubits,
                                            log = False)
    stop = time.time()
    duration = stop - start
    cost = min(cost_list_MLFMR)
    assignment = assignment_list_MLFMR[np.argmin(cost_list_MLFMR)]
    final_layout = assignment[-1][:num_qubits].tolist()
    start = time.time()
    try:
        extractor = PartitionedCircuitExtractor(graph=graph, partition_assignment=assignment, qpu_info=qpu_sizes, comm_info=[2]*num_partitions)
        final_circuit = extractor.extract_partitioned_circuit()
        final_layout = extractor.current_assignment[:num_qubits].tolist()
        duration_fixing = time.time() - start
        partitioned_circuit_opt_EPR = transpile(final_circuit, basis_gates=['cp', 'u', 'EPR'], seed_transpiler=seed)
        cost_post = partitioned_circuit_opt_EPR.count_ops().get('EPR', 0)
    except Exception as exc:
        duration_fixing = time.time() - start
        logging.warning("MLFM_R circuit extraction failed: %s", exc)
        cost_post = None
    # print(f'Number of communication qubits needed per qpu: {(final_circuit.num_qubits - sum(qpu_sizes))/num_partitions}')
    return cost, cost_post, duration, duration_fixing, 0, final_layout

def test_GATE_PACKED(circuit, qpu_sizes, num_partitions, seed):
    qpu_sizes = sorted(qpu_sizes)
    cost = sum(k*qpu_size for k,qpu_size in enumerate(qpu_sizes))
    duration = 0
    duration_fixing = 0
    return cost, cost, duration, duration_fixing, 0, None

def test_DETACHED_GATE(circuit, qpu_sizes, num_partitions, seed):
    qpu_sizes = sorted(qpu_sizes)
    cost = 2 * sum(qpu_sizes[:-3])
    if len(qpu_sizes) > 2:
        cost += qpu_sizes[-3]
    if len(qpu_sizes) > 1:
        cost += qpu_sizes[-2]
    duration = 0
    duration_fixing = 0
    return cost, cost, duration, duration_fixing, 0, None

def test_LINEAR_TOPOLOGY(circuit, qpu_sizes, num_partitions, seed):
    # Pair the smallest QPUs with the largest hop counts.
    num_qpus = len(qpu_sizes)
    cost = sum(2 * (num_qpus - k) * size for k, size in enumerate(sorted(qpu_sizes)[:-1], start=1))
    return cost, cost, 0, 0, 0, None

def test_TWO_PHASE(circuit, qpu_sizes, num_partitions, seed):
    num_qpus = len(qpu_sizes)
    num_qubits = sum(qpu_sizes)
    if len(set(qpu_sizes)) == 1:
        # For equal sizes, n / m is the size of one QPU.
        cost = (num_qubits * num_qpus - qpu_sizes[0] * (num_qpus % 2)) // 2
        return cost, cost, 0, 0, 0, None

    logging.warning("TWO_PHASE: unequal QPU sizes; reporting lower and upper bounds.")
    qpu_sizes = sorted(qpu_sizes, reverse=True)
    first_phase_cost = sum(k * size for k, size in enumerate(qpu_sizes))
    # The largest QPU size gives a conservative bound for the central QPU size.
    max_qpu_size = qpu_sizes[0]
    lower_bound = first_phase_cost + (num_qubits - max_qpu_size + 1) // 2
    upper_bound = first_phase_cost + num_qubits // 2
    return lower_bound, upper_bound, 0, 0, 0, None

def test_PYTKET_PE(circuit, qpu_sizes, num_partitions, seed):
    qpu_indices = list(range(num_partitions))
    qpu_cum_sizes = [0] + list(np.cumsum(qpu_sizes))
    qpu_qubits_ranges = [range(start, stop) for start,stop in zip(qpu_cum_sizes, qpu_cum_sizes[1:])]

    network = NISQNetwork(
        server_coupling=list(itertools.product(qpu_indices, qpu_indices)), # fully connected
        server_qubits={qpu_idx:list(qubits_range) for qpu_idx,qubits_range in enumerate(qpu_qubits_ranges)},
        server_ebit_mem={qpu_idx:2 for qpu_idx in qpu_indices}
    )

    start = time.time()
    """Equivalent to the workflow PartitionEmbed 
    cited in [Andres-Matrinez et al. 2024] and [Burt et al. 2025]

    Implemented by merging the pytket-dqc distributors
    - PartitioningHeterogeneous, which includes the HypergraphPartitioning
    - PartitioningHeterogeneousEmbedding, that includes embedding
    but removing the boundary reallocation of the latter (i.e. removing the 'Heterogeneous' part).
    """
    try:
        distribution = HypergraphPartitioning().allocate(circuit, network, seed=seed)
        refiner = RepeatRefiner(EagerHTypeMerge())
        refiner.refine(distribution)
    except Exception as exc:
        logging.warning("PYTKET_PE partitioning failed: %s", exc)
        return None, None, time.time() - start, 0.0, 0, None

    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    detached_count = distribution.detached_gate_count()
    final_layout = [distribution.placement.placement[q] for q in range(circuit.n_qubits)]
    start = time.time()
    try:
        distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
        duration_fixing = time.time() - start
        cost_post = ebit_cost(distributed_circuit)
    except Exception as exc:
        duration_fixing = time.time() - start
        logging.warning("PYTKET_PE circuit extraction failed: %s", exc)
        cost_post = None

    return cost_pre, cost_post, duration, duration_fixing, detached_count, final_layout

def test_PYTKET_PHE(circuit, qpu_sizes, num_partitions, seed):
    qpu_indices = list(range(num_partitions))
    qpu_cum_sizes = [0] + list(np.cumsum(qpu_sizes))
    qpu_qubits_ranges = [range(start, stop) for start,stop in zip(qpu_cum_sizes, qpu_cum_sizes[1:])]

    network = NISQNetwork(
        server_coupling=list(itertools.product(qpu_indices, qpu_indices)), # fully connected
        server_qubits={qpu_idx:list(qubits_range) for qpu_idx,qubits_range in enumerate(qpu_qubits_ranges)},
        server_ebit_mem={qpu_idx:2 for qpu_idx in qpu_indices}
    )

    start = time.time()
    """Equivalent to the workflow PartitionHeterogeneousEmbed 
    cited in [Andres-Matrinez et al. 2024] and recommended by Burt
    """

    try:
        distribution = PartitioningHeterogeneousEmbedding().distribute(circuit, network, seed=seed)
    except Exception as exc:
        logging.warning("PYTKET_PHE partitioning failed: %s", exc)
        return None, None, time.time() - start, 0.0, 0, None

    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    detached_count = distribution.detached_gate_count()
    final_layout = [distribution.placement.placement[q] for q in range(circuit.n_qubits)]
    start = time.time()
    try:
        distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
        duration_fixing = time.time() - start
        cost_post = ebit_cost(distributed_circuit)
    except Exception as exc:
        duration_fixing = time.time() - start
        logging.warning("PYTKET_PHE circuit extraction failed: %s", exc)
        cost_post = None

    return cost_pre, cost_post, duration, duration_fixing, detached_count, final_layout

def test_PYTKET_AESD(circuit, qpu_sizes, num_partitions, seed):
    qpu_indices = list(range(num_partitions))
    qpu_cum_sizes = [0] + list(np.cumsum(qpu_sizes))
    qpu_qubits_ranges = [range(start, stop) for start,stop in zip(qpu_cum_sizes, qpu_cum_sizes[1:])]

    network = NISQNetwork(
        server_coupling=list(itertools.product(qpu_indices, qpu_indices)), # fully connected
        server_qubits={qpu_idx:list(qubits_range) for qpu_idx,qubits_range in enumerate(qpu_qubits_ranges)},
        server_ebit_mem={qpu_idx:2 for qpu_idx in qpu_indices}
    )

    start = time.time()
    """Equivalent to the workflow EmbedSteinerDetach 
    cited in [Andres-Matrinez et al. 2024] 
    but with Annealer instead of KaHyPar, as in [Burt et al. 2024]

    Implemented by merging the pytket-dqc distributors
    - PartitioningAnnealing, which includes the annealing
    - CoverEmbedding, which includes the embedding
    - CoverEmbeddingSteiner, which includes the Steiner tree merging
    - CoverEmbeddingSteinerDetached, which includes the reallocation using detached gates
    """
    # PartitioningAnnealing
    # Redefine random allocator to have allocate be called with a seed, since Annealing().allocate calls its initial_place_method without passing its seed
    class SeededRandomAllocator(RandomAllocator):
        def __init__(self):
            self.random_allocator = RandomAllocator()
        def allocate(self, circ, network, **kwargs):
            return self.random_allocator.allocate(circ, network, seed=seed, **kwargs)
    try:
        distribution = Annealing().allocate(circuit, network, seed=seed, initial_place_method=SeededRandomAllocator())
        # CoverEmbedding
        VertexCover().refine(distribution)
        # Steiner
        refiner_list = [
            NeighbouringDTypeMerge(),
            IntertwinedDTypeMerge(),
        ]
        refiner = RepeatRefiner(SequenceRefiner(refiner_list))
        refiner.refine(distribution)
        # Detached
        DetachedGates().refine(distribution, seed=seed)
    except Exception as exc:
        logging.warning("PYTKET_AESD partitioning failed: %s", exc)
        return None, None, time.time() - start, 0.0, 0, None

    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    detached_count = distribution.detached_gate_count()
    final_layout = [distribution.placement.placement[q] for q in range(circuit.n_qubits)]
    start = time.time()
    try:
        distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
        duration_fixing = time.time() - start
        cost_post = ebit_cost(distributed_circuit)
    except Exception as exc:
        duration_fixing = time.time() - start
        logging.warning("PYTKET_AESD circuit extraction failed: %s", exc)
        cost_post = None

    return cost_pre, cost_post, duration, duration_fixing, detached_count, final_layout


def main():
    result_filenames = [
        "results-data-gcp-s.txt",
        "results-data-gcp-e.txt",
        "results-data-fgp-roee.txt",
        "results-data-mlfm-r.txt", 
        "results-data-pytket-pe.txt",
        "results-data-pytket-aesd.txt",
        "results-data-pytket-phe.txt",
        "results-data-linear-topology.txt",
        "results-data-two-phase.txt",
    ]
    method_names = [
        "GCP-S",
        "GCP-E",
        "FGP-rOEE",
        "MLFM_R",
        "PYTKET_PE",
        "PYTKET_AESD",
        "PYTKET_PHE",
        "LINEAR_TOPOLOGY",
        "TWO_PHASE",
    ]
    test_methods = [
        test_GCP_S, 
        test_GCP_E, 
        test_FGP, 
        test_MLFM_R, 
        test_PYTKET_PE, 
        test_PYTKET_AESD,
        test_PYTKET_PHE, 
        test_LINEAR_TOPOLOGY,
        test_TWO_PHASE,
    ]
    qft_methods = [
        get_QFT_circuit_qiskit, 
        get_QFT_circuit_qiskit, 
        get_QFT_circuit_qiskit, 
        get_QFT_circuit_qiskit, 
        get_QFT_circuit_pytket, 
        get_QFT_circuit_pytket,
        get_QFT_circuit_pytket, 
        lambda n, s=None: None,
        lambda n, s=None: None,
    ]

    for get_QFT_circuit, test_method, method_name, result_filename in zip(qft_methods, test_methods, method_names, result_filenames):
        print(f"Testing {method_name}")

        for num_partitions in [2,4]:
            print(f"Testing {num_partitions=}")

            output_string = ""

            for num_qubits in range(8, 48+1, 8):

                print(f"Testing {num_qubits=}")

                qpu_size = num_qubits // num_partitions
                qpu_sizes = [qpu_size] * num_partitions # Equal sized QPUs

                for seed in SEEDS:
                    np.random.seed(seed)
                    random.seed(seed)

                    circuit = get_QFT_circuit(num_qubits, seed)

                    output_string += f"{qpu_size=}, {num_qubits=}, {num_partitions=}, {seed=}\n"
                    output_string += f'Number of qubits in circuit {num_qubits}\n'
                    cost_pre, cost_post, duration, duration_fixing, detached_count, final_layout = test_method(
                        circuit, qpu_sizes, num_partitions, seed
                    )
                    output_string += f"Min e-bit count: {cost_pre}\n"
                    output_string += f"Post-extraction e-bit count: {cost_post}\n"
                    output_string += f"Time taken for {method_name}: {duration} seconds\n"
                    output_string += f"Time_fixing taken for {method_name}: {duration_fixing} seconds\n"
                    output_string += f"Detached count for {method_name}: {detached_count} gates\n"
                    output_string += f"Final layout: {final_layout}\n\n"

            filepath = Path(__file__).resolve().parent / f'results_few_qpus_noncore/{num_partitions}_qpus/{result_filename}'
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with filepath.open('w') as f:
                print(output_string, file=f)

if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()