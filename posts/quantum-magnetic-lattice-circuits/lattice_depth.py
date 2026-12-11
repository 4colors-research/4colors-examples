# Reduce two-qubit depth in Hamiltonian simulation circuits: Reproduce, Step 1 (compile one time step) and Step 2 (budgets and repeated runs)
# https://4colors-research.com/insights/quantum-magnetic-lattice-circuits/

# --- post block 1 ---
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

side = 8
coupling, field, dt = 1.0, 0.5, 0.1


def site(row, col):
    return row * side + col


bond_layers = [
    [
        (site(r, c), site(r, c + 1))
        for r in range(side)
        for c in range(0, side - 1, 2)
    ],
    [
        (site(r, c), site(r, c + 1))
        for r in range(side)
        for c in range(1, side - 1, 2)
    ],
    [
        (site(r, c), site(r + 1, c))
        for r in range(0, side - 1, 2)
        for c in range(side)
    ],
    [
        (site(r, c), site(r + 1, c))
        for r in range(1, side - 1, 2)
        for c in range(side)
    ],
]

circuit = QuantumCircuit(side * side)
for layer in bond_layers:
    for a, b in layer:
        circuit.rzz(2 * coupling * dt, a, b)
for qubit in range(side * side):
    circuit.rx(2 * field * dt, qubit)

# or targets.from_qiskit(backend)
target = targets.design_lattice("heavy_hex_156_cz")
res = compiler.compile(circuit, target, time_budget_s=8, seed=42)
if res.circuit is None:  # a stopped job without a circuit
    raise SystemExit(f"no circuit: {res.status} {res.reason}")

compiled = res.to_qiskit()
recount = compiled.depth(lambda instr: instr.operation.num_qubits == 2)
print(res.status)                       # finished
print(res.metrics["two_qubit_gates"])   # CZ gates after compilation
# layers of CZ gates; at least 8 without routing
print(res.metrics["two_qubit_depth"])
# the same depth, recounted by Qiskit
print(recount)
# what has been checked about the answer
print(res.verification.label)

# --- post block 2 ---
from fourcolors.quantum import compiler

for budget in (1, 3, 8):
    for seed in (42, 43, 44):
        res = compiler.compile(
            circuit, target, time_budget_s=budget, seed=seed
        )
        if res.circuit is None:
            # no circuit for this budget and seed
            print(budget, seed, res.status)
            continue
        # budget (s), seed, CZ depth
        print(budget, seed, res.metrics["two_qubit_depth"])
