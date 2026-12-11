# Fit more excitation operators within a quantum circuit budget: Step three, search for the longest prefix that fits
# https://4colors-research.com/insights/quantum-observables-and-noise/

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

# illustrative ranking,
ranked = [(0, 1, 2, 3), (4, 5, 6, 7), (2, 3, 4, 5), (0, 2, 4, 6),
          # most useful operator first
          (1, 3, 5, 7), (1, 2, 5, 6), (0, 3, 4, 7), (2, 5, 6, 7)]
# illustrative; the tutorial uses 16 circuits and 300 layers
n_circuits, depth_limit = 2, 40
target = targets.design_lattice("heavy_hex_156_cz")


def deepest(prefix):
    depths = []
    for c in range(n_circuits):
        circuit = QuantumCircuit(8)
        # deal the operators to the circuits in ranked order
        for qubits in prefix[c::n_circuits]:
            pairs = list(zip(qubits, qubits[1:]))
            for a, b in pairs:
                circuit.cx(a, b)
            circuit.rz(0.1, qubits[-1])
            for a, b in reversed(pairs):
                circuit.cx(a, b)
        res = compiler.compile(
            circuit, target, time_budget_s=1, seed=1, objective="depth"
        )
        if res.circuit is None:  # stopped before a first answer
            raise SystemExit(f"no circuit: {res.status}, {res.reason}")
        depths.append(res.metrics["two_qubit_depth"])
    return max(depths)


fits = []
for k in range(1, len(ranked) + 1):
    depth = deepest(ranked[:k])
    print(k, depth)  # operators in the packing, and its deepest circuit
    if depth <= depth_limit:
        fits.append(k)
print(max(fits, default=0))  # the longest prefix found that fits
