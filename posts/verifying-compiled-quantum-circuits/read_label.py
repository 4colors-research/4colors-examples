# Read a compiled circuit’s verification result: Step three, read the returned label
# https://4colors-research.com/explore/verifying-compiled-quantum-circuits/

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

# Compute a predicate into a scratch qubit, apply a phase, then uncompute.
compute = QuantumCircuit(8)
for i in range(0, 6, 2):
    compute.ccx(i, i + 1, 6)
compute.cx(6, 7)

circuit = QuantumCircuit(8)
circuit.compose(compute, inplace=True)
circuit.rz(0.4, 7)
circuit.compose(compute.inverse(), inplace=True)

target = targets.design_lattice("heavy_hex_156_cz")  # a bundled 156-qubit design
result = compiler.compile(circuit, target, time_budget_s=1, verify="wait")
if result.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {result.status}, {result.reason}")

print(result.verification.label)        # what the independent check proved
print(result.verification.reason)       # one sentence on why the label is what it is
print(result.mapping["initial_layout"]) # where each of your qubits starts
print(result.mapping["final_layout"])   # where each of your qubits ends
print(result.metrics["two_qubit_gates"])  # native two-qubit gates in the returned circuit
