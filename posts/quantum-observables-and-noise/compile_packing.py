# Fit more excitation operators within a quantum circuit budget: Step one, compile a packing and check its deepest circuit
# https://4colors-research.com/insights/quantum-observables-and-noise/

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets


# a ZZZZ rotation, the core of a double excitation
def add_operator(circuit, qubits, angle):
    pairs = list(zip(qubits, qubits[1:]))
    for a, b in pairs:
        circuit.cx(a, b)
    circuit.rz(angle, qubits[-1])
    for a, b in reversed(pairs):
        circuit.cx(a, b)


packing = [  # two circuits, each a list of operators on 8 logical qubits
    [(0, 1, 2, 3), (2, 3, 4, 5), (4, 5, 6, 7)],
    [(0, 2, 4, 6), (1, 3, 5, 7)],
]
# or targets.from_qiskit(backend) for your device
target = targets.design_lattice("heavy_hex_156_cz")
couplers = {frozenset(pair) for pair in target.description["couplers"]}
depth_limit = 300

depths = []
for operators in packing:
    circuit = QuantumCircuit(8)
    for qubits in operators:
        add_operator(circuit, qubits, 0.1)
    res = compiler.compile(
        circuit, target, time_budget_s=10, seed=1, objective="depth"
    )
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
    compiled = res.to_qiskit()
    # every two-qubit gate must sit on a coupler of the target
    for gate in compiled.data:
        if gate.operation.num_qubits == 2:
            assert (
                frozenset(compiled.find_bit(q).index for q in gate.qubits)
                in couplers
            )
    depths.append(
        compiled.depth(lambda gate: gate.operation.num_qubits == 2)
    )
    # two-qubit depth: reported, and recounted locally
    print(res.metrics["two_qubit_depth"], depths[-1])
    # what has been checked about this circuit
    print(res.verification.label)

# the deepest circuit, which decides whether the packing fits
print(max(depths))
# True if the whole packing fits the limit
print(max(depths) <= depth_limit)
