# Swap networks: plan the interaction order before routing: Example 3, measure what dropping an edge costs
# https://4colors-research.com/insights/swap-networks-for-quantum-optimization/

from itertools import product
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

full = {(0, 1): 1, (1, 2): 1, (2, 3): 1, (0, 2): 5}  # edge: weight
native = {e: w for e, w in full.items() if e != (0, 2)}  # the device cannot couple 0 and 2
D = sum(abs(w) for e, w in full.items() if e not in native)

def cut(x, edges):  # Max-Cut score of assignment x
    return sum(w for (i, j), w in edges.items() if x[i] != x[j])

assignments = list(product((0, 1), repeat=4))
best_full = max(cut(x, full) for x in assignments)
x_hat = max(assignments, key=lambda x: cut(x, native))  # the surrogate's exact optimum
print(D, best_full, cut(x_hat, full))  # 5 7 3: removed weight, full optimum, surrogate's full score
print(best_full - cut(x_hat, full) <= D)  # True: the loss is within the bound

def cost_layer(edges, gamma=0.4):
    qc = QuantumCircuit(4)
    for (i, j), w in edges.items():
        qc.rzz(gamma * w, i, j)
    return qc

target = targets.design_lattice("heavy_hex_156_cz")
for name, edges in (("full graph", full), ("native subgraph", native)):
    res = compiler.compile(cost_layer(edges), target, time_budget_s=10)
    if res.circuit is None:
        raise SystemExit(f"{name}: no circuit, status {res.status}")
    print(name, res.metrics["two_qubit_gates"])  # two-qubit gates after compiling
    print(name, res.metrics["two_qubit_depth"])  # depth counting two-qubit gates only
