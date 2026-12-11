# Fit more excitation operators within a quantum circuit budget: Step two, compare with an equal-time Qiskit baseline
# https://4colors-research.com/insights/quantum-observables-and-noise/

import time

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from fourcolors.quantum import compiler, targets

circuit = QuantumCircuit(8)
# the first circuit of the packing
for qubits in [(0, 1, 2, 3), (2, 3, 4, 5), (4, 5, 6, 7)]:
    pairs = list(zip(qubits, qubits[1:]))
    for a, b in pairs:
        circuit.cx(a, b)
    circuit.rz(0.1, qubits[-1])
    for a, b in reversed(pairs):
        circuit.cx(a, b)

target = targets.design_lattice("heavy_hex_156_cz")
coupling = CouplingMap(
    [list(pair) for pair in target.description["couplers"]]
)
coupling.make_symmetric()

best, seed, start = None, 0, time.perf_counter()
# Qiskit level 3, a new seed each time, for 10 s
while time.perf_counter() - start < 10:
    out = transpile(
        circuit,
        coupling_map=coupling,
        basis_gates=["cz", "rz", "sx", "x"],
        optimization_level=3,
        seed_transpiler=seed,
    )
    depth = out.depth(lambda gate: gate.operation.num_qubits == 2)
    best = depth if best is None else min(best, depth)
    seed += 1

res = compiler.compile(
    circuit, target, time_budget_s=10, seed=1, objective="depth"
)
if res.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {res.status}, {res.reason}")
print(seed)                            # Qiskit compiles that fitted in 10 s
print(best)                            # Qiskit's shallowest two-qubit depth
# the Compiler's two-qubit depth at 10 s
print(res.metrics["two_qubit_depth"])
