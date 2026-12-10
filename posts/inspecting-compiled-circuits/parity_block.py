# Reading compiled quantum circuits gate by gate: Inspect one block
# https://4colors-research.com/explore/inspecting-compiled-circuits/

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler

block = QuantumCircuit(4)
for q in (0, 1, 2):
    block.cx(q, 3)       # compute: parity of qubits 0-2 onto qubit 3
block.rz(0.8, 3)         # act
for q in (2, 1, 0):
    block.cx(q, 3)       # uncompute

line = {"format_version": 2, "n_qubits": 4, "two_qubit_gate": "cz",
        "couplers": [[0, 1], [1, 2], [2, 3]]}  # a four-qubit line, described inline
res = compiler.compile(block, line, time_budget_s=1)
if res.circuit is None:
    raise SystemExit(f"no circuit: {res.status} {res.reason}")

print(res.metrics["two_qubit_gates"])  # native CZ gates; the input has 6 CNOTs
print(res.mapping["initial_layout"])   # where each of your qubits starts on the line
print(res.mapping["final_layout"])     # where each ends
print(res.to_qiskit().draw())          # the compiled block, to read gate by gate
