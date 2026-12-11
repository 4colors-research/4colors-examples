# Approximate QFT: decide which rotations to keep: Step one, build, bound and compile a truncated QFT
# https://4colors-research.com/insights/approximate-quantum-fourier-transforms/

from math import pi

from qiskit import QuantumCircuit
from qiskit.quantum_info import random_statevector
from fourcolors.quantum import compiler, targets

n, cutoff = 16, 4


def qft(keep):
    circuit = QuantumCircuit(n)
    for j in reversed(range(n)):
        circuit.h(j)
        for k in range(max(0, j - keep), j):
            # keep phases with distance <= keep
            circuit.cp(pi / 2 ** (j - k), k, j)
    for j in range(n // 2):
        circuit.swap(j, n - j - 1)
    return circuit


exact, truncated = qft(n - 1), qft(cutoff)
# n - d phases dropped at distance d
bound = min(2, sum((n - d) * pi / 2 ** d for d in range(cutoff + 1, n)))
states = [random_statevector(2 ** n, seed=s) for s in (1, 2)]
overlap = min(
    abs(s.evolve(exact).inner(s.evolve(truncated))) for s in states
)
# guaranteed limit on the distance from the exact QFT, over all inputs
print(bound)
# smallest overlap with the exact QFT on the two sampled states
print(overlap)

# or targets.from_qiskit(backend) for your device
target = targets.design_lattice("heavy_hex_156_cz")
for name, circuit in (("exact", exact), ("truncated", truncated)):
    res = compiler.compile(circuit, target, time_budget_s=10, seed=1)
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
    compiled = res.to_qiskit()
    # native two-qubit gates after compiling
    print(name, res.metrics["two_qubit_gates"])
    # the same count, recounted locally
    print(name, sum(i.operation.num_qubits == 2 for i in compiled.data))
    # the label reads pending until the background check ends
    check = res.wait_verification(timeout=300)
    # what was checked against the circuit you sent
    print(name, check.label)
