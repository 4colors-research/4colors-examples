# Read a compiled circuit’s verification result: Step five, check a large parameterized circuit at Clifford angles
# https://4colors-research.com/explore/verifying-compiled-quantum-circuits/

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp
from fourcolors.quantum import compiler

n, layers = 60, 2
gamma = ParameterVector("gamma", layers)
beta = ParameterVector("beta", layers)

ansatz = QuantumCircuit(n)
ansatz.h(range(n))
for layer in range(layers):
    for i in range(n):
        ansatz.rzz(gamma[layer], i, (i + 1) % n)  # a ring of couplings
    ansatz.rx(beta[layer], range(n))

line = {"format_version": 2, "n_qubits": n, "two_qubit_gate": "cz",
        "couplers": [[i, i + 1] for i in range(n - 1)]}
result = compiler.compile(ansatz, line, time_budget_s=5, verify="wait")
if result.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {result.status}, {result.reason}")
compiled = result.to_qiskit()
start = result.mapping["initial_layout"]
end = result.mapping["final_layout"]


def pauli_on(kind, qubit):
    z, x = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    (z if kind == "Z" else x)[qubit] = True
    return Pauli((z, x))


def placed(pauli, layout):
    z, x = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    z[layout], x[layout] = pauli.z, pauli.x
    return Pauli((z, x, pauli.phase))


def image(pauli, circuit):
    """U P U† for the circuit's unitary U, followed gate by gate as a sum of Pauli terms. Exact for any gate, so
    it also reads a compiled circuit that splits a Clifford operation into rotations that are not Clifford."""
    op = SparsePauliOp(pauli)
    for inst in circuit.data:
        qubits = [circuit.find_bit(b).index for b in inst.qubits]
        if not qubits or not (op.paulis.x | op.paulis.z)[:, qubits].any():
            # a global phase, or a gate where every term is the identity
            continue
        g = SparsePauliOp.from_operator(Operator(inst.operation))
        op = (
            op.compose(g, qargs=qubits)
            .compose(g.adjoint(), qargs=qubits, front=True)
            .simplify()
        )
    return op


def same_at(values):
    ours = Clifford(ansatz.assign_parameters(values))
    theirs = compiled.assign_parameters(values)
    for i in range(n):
        for kind in "XZ":
            want = pauli_on(kind, i).evolve(ours, frame="s")
            got = image(pauli_on(kind, start[i]), theirs)
            if not got.equiv(SparsePauliOp(placed(want, end))):
                return False
    return True


q = np.pi / 2
tests = [{gamma: [q, 2 * q], beta: [3 * q, q]},
         {gamma: [2 * q, 3 * q], beta: [q, 2 * q]},
         {gamma: [3 * q, q], beta: [2 * q, 3 * q]}]

# the parameter names, sorted by name as in ansatz.parameters
print(result.parameters)
# unverified: wider than the service's check covers
print(result.verification.label)
print(result.verification.reason)  # the size reason
# True where both circuits agree at those angles
print([same_at(values) for values in tests])
