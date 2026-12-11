# How a hardware graph changes circuit compilation: Compile the comparison yourself
# https://4colors-research.com/insights/quantum-hardware-topology/

from math import pi
import networkx as nx
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler

n = 16
graphs = {
    "line": [[i, i + 1] for i in range(n - 1)],
    "ring": [[i, (i + 1) % n] for i in range(n)],
    "grid": [[i, i + 1] for i in range(n) if i % 4 < 3]
    + [[i, i + 4] for i in range(n - 4)],
    "tree": [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [3, 5],
        [4, 6],
        [5, 7],
        [6, 8],
        [7, 9],
        [7, 10],
        [8, 11],
        [9, 12],
        [10, 13],
        [11, 14],
        [11, 15],
    ],
    "cell": [
        [0, 1],
        [1, 2],
        [1, 7],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [5, 8],
        [7, 10],
        [8, 14],
        [9, 10],
        [10, 11],
        [11, 12],
        [12, 13],
        [12, 15],
        [13, 14],
    ],
}


def zz_layer(pairs, start_in_superposition):
    qc = QuantumCircuit(n)
    if start_in_superposition:
        qc.h(range(n))
    for a, b in pairs:
        qc.rzz(0.4, a, b)  # a ZZ interaction at a generic angle
    qc.rx(0.2, range(n))
    return qc


qft = QuantumCircuit(n)  # the 16-qubit QFT without its final swaps
for j in range(n):
    qft.h(j)
    for k in range(j + 1, n):
        qft.cp(pi / 2 ** (k - j), k, j)

circuits = {
    # its interactions are the grid's couplers
    "Ising": zz_layer(graphs["grid"], False),
    "QAOA": zz_layer(nx.random_regular_graph(3, n, seed=16).edges, True),
    "QFT": qft,
}
for cname, circuit in circuits.items():
    for gname, couplers in graphs.items():
        target = {
            "format_version": 2,
            "n_qubits": n,
            "two_qubit_gate": "cz",
            "couplers": couplers,
        }
        result = compiler.compile(circuit, target, time_budget_s=10, seed=1)
        if result.circuit is None:  # stopped before a first answer
            raise SystemExit(
                f"no circuit: {result.status}, {result.reason}"
            )
        # circuit, graph, two-qubit gates
        print(cname, gname, result.metrics["two_qubit_gates"])
        # circuit, graph, layers of two-qubit gates
        print(cname, gname, result.metrics["two_qubit_depth"])
