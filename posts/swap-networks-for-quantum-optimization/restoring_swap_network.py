# Swap networks: plan the interaction order before routing: Example 1, the logical layer and a restoring swap network
# https://4colors-research.com/insights/swap-networks-for-quantum-optimization/

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from fourcolors.quantum import compiler, targets

n = 5
gamma = 0.4
pairs = {(i, j) for i in range(n) for j in range(i + 1, n)}  # every pair interacts

# the logical layer: one rotation per pair, in any order
direct = QuantumCircuit(n)
for i, j in sorted(pairs):
    direct.rzz(gamma, i, j)

# the same layer as a line swap network
network = QuantumCircuit(n)
labels = list(range(n))  # labels[p] is the logical qubit now at position p
met, swaps = set(), []
for layer in range(n):
    for p in range(layer % 2, n - 1, 2):
        network.rzz(gamma, p, p + 1)  # the two logical qubits here meet
        met.add(tuple(sorted((labels[p], labels[p + 1]))))
        network.swap(p, p + 1)
        swaps.append((p, p + 1))
        labels[p], labels[p + 1] = labels[p + 1], labels[p]
for p, q in reversed(swaps):
    network.swap(p, q)  # restore the original order

print(met == pairs)  # True: every pair met once
print(Operator(direct).equiv(Operator(network)))  # True: both circuits are the same operation

target = targets.design_lattice("heavy_hex_156_cz")  # a bundled 156-qubit design
for name, circuit in (("direct", direct), ("swap network", network)):
    res = compiler.compile(circuit, target, time_budget_s=10)
    if res.circuit is None:  # a job stopped before it found a circuit
        raise SystemExit(f"{name}: no circuit, status {res.status}")
    print(name, res.metrics["two_qubit_gates"])  # two-qubit gates after compiling
    print(name, res.metrics["two_qubit_depth"])  # depth counting two-qubit gates only
    print(name, res.verification.label)          # what was checked about the answer
