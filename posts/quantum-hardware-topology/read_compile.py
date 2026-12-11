# How a hardware graph changes circuit compilation: Read a compile against its graph
# https://4colors-research.com/insights/quantum-hardware-topology/

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler

n = 16
grid = [[i, i + 1] for i in range(n) if i % 4 < 3] + [
    [i, i + 4] for i in range(n - 4)
]
line = [[i, i + 1] for i in range(n - 1)]
circuit = QuantumCircuit(n)
for a, b in grid:
    circuit.rzz(0.4, a, b)
circuit.rx(0.2, range(n))

target = {
    "format_version": 2,
    "n_qubits": n,
    "two_qubit_gate": "cz",
    "couplers": line,
}
result = compiler.compile(circuit, target, time_budget_s=10, seed=1)
if result.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {result.status}, {result.reason}")

couplers = {frozenset(pair) for pair in line}
start = result.mapping["initial_layout"]
compiled = result.to_qiskit()
gates = [
    [compiled.find_bit(q).index for q in op.qubits]
    for op in compiled.data
    if op.operation.num_qubits == 2 and op.operation.name != "barrier"
]

# no-routing cost: two CZ per ZZ rotation
print(2 * len(grid))
# compiled count; the excess is routing
print(result.metrics["two_qubit_gates"])
# interactions adjacent at the start
print(sum(frozenset((start[a], start[b])) in couplers for a, b in grid))
# the physical qubit where each of your qubits ends
print(result.mapping["final_layout"])
# True: your recount matches the reported count
print(len(gates) == result.metrics["two_qubit_gates"])
# True: every two-qubit gate is on a coupler
print(all(frozenset(pair) in couplers for pair in gates))
