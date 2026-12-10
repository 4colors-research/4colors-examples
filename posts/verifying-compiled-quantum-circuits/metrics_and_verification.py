# Read a compiled circuit’s verification result: Read metrics and verification together
# https://4colors-research.com/explore/verifying-compiled-quantum-circuits/

from math import pi
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

circuit = QuantumCircuit(5)  # a five-qubit Fourier transform, without the final swaps
for j in range(5):
    circuit.h(j)
    for k in range(j + 1, 5):
        circuit.cp(pi / 2 ** (k - j), k, j)

target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend)
texts = {}
for mode in ("exact", "per_block"):
    res = compiler.compile(circuit, target, time_budget_s=1, approximation_mode=mode, verify="wait")
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
    texts[mode] = res.circuit
    print(mode, res.metrics["two_qubit_gates"], res.metrics["two_qubit_depth"])  # mode, two-qubit gates, two-qubit depth
    print(mode, res.verification.label)      # verified, approximate or unverified
    print(mode, res.verification.exactness)  # exact, or approximated if the answer used approximation

print(texts["exact"] == texts["per_block"])  # True only if the two circuits are identical
