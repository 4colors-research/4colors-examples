# Swap networks: plan the interaction order before routing: Example 2, leave the order reversed
# https://4colors-research.com/insights/swap-networks-for-quantum-optimization/

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from fourcolors.quantum import compiler, targets

n, gamma = 5, 0.4
network = QuantumCircuit(n)
labels = list(range(n))  # labels[p] is the logical qubit now at position p
for layer in range(n):
    for p in range(layer % 2, n - 1, 2):
        network.rzz(gamma, p, p + 1)
        network.swap(p, p + 1)
        labels[p], labels[p + 1] = labels[p + 1], labels[p]
print(labels)  # [4, 3, 2, 1, 0]: the order on the line is reversed

# independent check: the logical layer followed by a reversal of the line
reference = QuantumCircuit(n)
for i in range(n):
    for j in range(i + 1, n):
        reference.rzz(gamma, i, j)
for p in range(n // 2):
    reference.swap(p, n - 1 - p)
print(Operator(network).equiv(Operator(reference)))  # True: same layer, reversed output

target = targets.design_lattice("heavy_hex_156_cz")
res = compiler.compile(network, target, time_budget_s=10)
if res.circuit is None:
    raise SystemExit(f"no circuit, status {res.status}")
print(res.metrics["two_qubit_gates"])  # two-qubit gates, to compare with Example 1's network
print(res.mapping["final_layout"])     # the physical qubit holding each of your qubits at the end
print(res.verification.label)          # what was checked about the answer
