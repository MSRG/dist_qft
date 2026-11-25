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
from pytket.circuit import Circuit as PytketCircuit
from pytket.extensions.qiskit import qiskit_to_tk
from pytket_dqc_cpp.allocators import Annealing, HypergraphPartitioning
from pytket_dqc_cpp.allocators import Random as RandomAllocator
from pytket_dqc_cpp.distributors import (Distributor,
                                         PartitioningHeterogeneousEmbedding)
from pytket_dqc_cpp.networks import NISQNetwork
from pytket_dqc_cpp.refiners import (DetachedGates, EagerHTypeMerge,
                                     IntertwinedDTypeMerge, NeighbouringDTypeMerge,
                                     RepeatRefiner, SequenceRefiner, VertexCover)
from pytket_dqc_cpp.utils import DQCPass, ebit_cost
from qiskit import QuantumCircuit as QiskitCircuit
from qiskit import transpile
from qiskit.circuit.library import QFT

SEED = 56426435


def get_QFT_circuit_qiskit(num_qubits):
    circ = QiskitCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):
        # disqco circuit extraction only works for u gates
        circ.u(np.pi/2, 0, np.pi, num_qubits-1-i) # h gate
        for j in range(i + 1, num_qubits):
            circ.cp(np.pi / 2 ** (j - i), num_qubits-1-i, num_qubits-1-j)
    return circ

def get_QFT_circuit_pytket(num_qubits):
    circ = PytketCircuit(num_qubits, name="$$QFT$$")
    for i in range(num_qubits):
        circ.H(num_qubits-1-i)
        for j in range(i + 1, num_qubits):
            circ.CU1(1 / 2 ** (j - i), num_qubits-1-i, num_qubits-1-j)
    return circ


def _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing):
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
    graph = QuantumCircuitHyperGraph(circuit, group_gates=gate_packing, anti_diag=True, map_circuit=True)
    start = time.time()
    extractor = PartitionedCircuitExtractor(graph=graph,
                                            partition_assignment=[layer[:num_qubits] for layer in assignment],
                                            qpu_info=qpu_sizes,
                                            comm_info=[2]*num_partitions)
    final_circuit = extractor.extract_partitioned_circuit()
    stop = time.time()
    duration_fixing = stop - start
    partitioned_circuit_opt_EPR = transpile(final_circuit, basis_gates=['cp', 'u', 'EPR'])
    cost_post = partitioned_circuit_opt_EPR.count_ops().get('EPR', 0)
    return cost, cost_post, duration, duration_fixing, 0

def test_GCP_S(circuit, qpu_sizes, num_partitions):
    return _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing=False)

def test_GCP_E(circuit, qpu_sizes, num_partitions):
    return _test_GCP(circuit, qpu_sizes, num_partitions, gate_packing=True)

def test_FGP(circuit, qpu_sizes, num_partitions):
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
    # No circuit extraction is performed, so there is no separate
    # post-extraction cost: the partitioning cost is used for both.
    return cost, cost, duration, duration_fixing, 0

def test_MLFM_R(circuit, qpu_sizes, num_partitions):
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
    start = time.time()
    extractor = PartitionedCircuitExtractor(graph=graph, partition_assignment=assignment, qpu_info=qpu_sizes, comm_info=[2]*num_partitions)
    final_circuit = extractor.extract_partitioned_circuit()
    stop = time.time()
    duration_fixing = stop - start
    partitioned_circuit_opt_EPR = transpile(final_circuit, basis_gates=['cp', 'u', 'EPR'])
    cost_post = partitioned_circuit_opt_EPR.count_ops().get('EPR', 0)
    # print(f'Number of communication qubits needed per qpu: {(final_circuit.num_qubits - sum(qpu_sizes))/num_partitions}')
    return cost, cost_post, duration, duration_fixing, 0

def test_GATE_PACKED(circuit, qpu_sizes, num_partitions):
    qpu_sizes = sorted(qpu_sizes)
    cost = sum(k*qpu_size for k,qpu_size in enumerate(qpu_sizes))
    duration = 0
    duration_fixing = 0
    return cost, cost, duration, duration_fixing, 0

def test_DETACHED_GATE(circuit, qpu_sizes, num_partitions):
    qpu_sizes = sorted(qpu_sizes)
    cost = 2 * sum(qpu_sizes[:-3])
    if len(qpu_sizes) > 2:
        cost += qpu_sizes[-3]
    if len(qpu_sizes) > 1:
        cost += qpu_sizes[-2]
    duration = 0
    duration_fixing = 0
    return cost, cost, duration, duration_fixing, 0

def test_LINEAR_TOPOLOGY(circuit, qpu_sizes, num_partitions):
    # Pair the smallest QPUs with the largest hop counts.
    num_qpus = len(qpu_sizes)
    cost = sum(2 * (num_qpus - k) * size for k, size in enumerate(sorted(qpu_sizes)[:-1], start=1))
    return cost, cost, 0, 0, 0

def test_TWO_PHASE(circuit, qpu_sizes, num_partitions):
    num_qpus = len(qpu_sizes)
    num_qubits = sum(qpu_sizes)
    if len(set(qpu_sizes)) == 1:
        # For equal sizes, n / m is the size of one QPU.
        cost = (num_qubits * num_qpus - qpu_sizes[0] * (num_qpus % 2)) // 2
        return cost, cost, 0, 0, 0

    logging.warning("TWO_PHASE: unequal QPU sizes; reporting lower and upper bounds.")
    qpu_sizes = sorted(qpu_sizes, reverse=True)
    first_phase_cost = sum(k * size for k, size in enumerate(qpu_sizes))
    # The largest QPU size gives a conservative bound for the central QPU size.
    max_qpu_size = qpu_sizes[0]
    lower_bound = first_phase_cost + (num_qubits - max_qpu_size + 1) // 2
    upper_bound = first_phase_cost + num_qubits // 2
    return lower_bound, upper_bound, 0, 0, 0

def test_PYTKET_PE(circuit, qpu_sizes, num_partitions):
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
    distribution = HypergraphPartitioning().allocate(circuit, network, seed=SEED)
    refiner = RepeatRefiner(EagerHTypeMerge())
    refiner.refine(distribution)
    
    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    # distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
    # cost_post = ebit_cost(distributed_circuit)
    # nl_count = distribution.non_local_gate_count()
    start = time.time()
    distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
    stop = time.time()
    duration_fixing = stop - start
    cost_post = ebit_cost(distributed_circuit)
    # nl_count = distribution.non_local_gate_count()
    detached_count = distribution.detached_gate_count()

    # print(f"{cost_pre=}")
    # print(f"{cost_post=}")
    # print(f"{nl_count=}")
    # print(f"{detached_count=}")
    
    return cost_pre, cost_post, duration, duration_fixing, detached_count

def test_PYTKET_PHE(circuit, qpu_sizes, num_partitions):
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

    distribution = PartitioningHeterogeneousEmbedding().distribute(circuit, network, seed=SEED)

    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    start = time.time()
    distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
    stop = time.time()
    duration_fixing = stop - start
    cost_post = ebit_cost(distributed_circuit)
    detached_count = distribution.detached_gate_count()

    return cost_pre, cost_post, duration, duration_fixing, detached_count

def test_PYTKET_AESD(circuit, qpu_sizes, num_partitions):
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
            return self.random_allocator.allocate(circ, network, seed=SEED, **kwargs)
    distribution = Annealing().allocate(circuit, network, seed=SEED, initial_place_method=SeededRandomAllocator())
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
    DetachedGates().refine(distribution, seed=SEED)

    stop = time.time()
    duration = stop - start

    cost_pre = distribution.cost()
    start = time.time()
    distributed_circuit = distribution.to_pytket_circuit(allow_update=True)
    stop = time.time()
    duration_fixing = stop - start
    cost_post = ebit_cost(distributed_circuit)
    detached_count = distribution.detached_gate_count()

    return cost_pre, cost_post, duration, duration_fixing, detached_count


def main():
    np.random.seed(SEED)
    random.seed(SEED)

    # The plot script reads the core results and adds floor(n/2) teleportations
    # to them. Only the dedicated non-core analytical methods run here.
    result_filenames = [
        # "results-data-gcp-s.txt",
        # "results-data-gcp-e.txt",
        # "results-data-fgp-roee.txt",
        # "results-data-mlfm-r.txt", 
        # "results-data-gate-packed.txt",
        # "results-data-gate-detached.txt",
        # "results-data-pytket-pe.txt",
        # "results-data-pytket-aesd.txt",
        # "results-data-pytket-phe.txt",
        "results-data-linear-topology.txt",
        "results-data-two-phase.txt",
    ]
    method_names = [
        # "GCP-S",
        # "GCP-E",
        # "FGP-rOEE",
        # "MLFM_R",
        # "GATE_PACKED",
        # "DETACHED_GATE",
        # "PYTKET_PE",
        # "PYTKET_AESD",
        # "PYTKET_PHE",
        "LINEAR_TOPOLOGY",
        "TWO_PHASE",
    ]
    test_methods = [
        # test_GCP_S, 
        # test_GCP_E, 
        # test_FGP, 
        # test_MLFM_R, 
        # test_GATE_PACKED, 
        # test_DETACHED_GATE,
        # test_PYTKET_PE, 
        # test_PYTKET_AESD,
        # test_PYTKET_PHE, 
        test_LINEAR_TOPOLOGY,
        test_TWO_PHASE,
    ]
    qft_methods = [
        # get_QFT_circuit_qiskit, 
        # get_QFT_circuit_qiskit, 
        # get_QFT_circuit_qiskit, 
        # get_QFT_circuit_qiskit, 
        # lambda n: None, 
        # lambda n: None, 
        # get_QFT_circuit_pytket, 
        # get_QFT_circuit_pytket,
        # get_QFT_circuit_pytket, 
        lambda n: None,
        lambda n: None,
    ]

    for get_QFT_circuit, test_method, method_name, result_filename in zip(qft_methods, test_methods, method_names, result_filenames):
        print(f"Testing {method_name}")

        qpu_size = 8

        output_string = ""

        for num_partitions in range(2, 6+1):
            num_qubits = num_partitions * qpu_size

            print(f"Testing {num_partitions=}")

            circuit = get_QFT_circuit(num_qubits)

            qpu_sizes = [qpu_size] * num_partitions # Equal sized QPUs

            output_string += f"{qpu_size=}, {num_qubits=}, {num_partitions=}\n"

            output_string += f'Number of qubits in circuit {num_qubits}\n'
            cost_pre, cost_post, time, time_fixing, detached_count = test_method(circuit, qpu_sizes, num_partitions)
            output_string += f"Min e-bit count: {cost_pre}\n"
            output_string += f"Post-extraction e-bit count: {cost_post}\n"
            output_string += f"Time taken for {method_name}: {time} seconds\n"
            output_string += f"Time_fixing taken for {method_name}: {time_fixing} seconds\n"
            output_string += f"Detached count for {method_name}: {detached_count} gates\n\n"

        filepath = Path(f'./results_many_qpus_noncore/{result_filename}')
        with filepath.open('w') as f:
            print(output_string, file=f)

if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()