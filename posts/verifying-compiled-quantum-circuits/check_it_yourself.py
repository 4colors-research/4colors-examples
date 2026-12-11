# Read a compiled circuit’s verification result: Check the returned circuit yourself
# https://4colors-research.com/explore/verifying-compiled-quantum-circuits/

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, random_unitary
from fourcolors.quantum import compiler

# a Toffoli between Hadamards, then a controlled phase
circuit = QuantumCircuit(3)
circuit.h(2)
circuit.ccx(0, 1, 2)
circuit.h(2)
circuit.cp(0.7, 0, 2)

line = {"format_version": 2, "n_qubits": 5, "two_qubit_gate": "cz",
        "couplers": [[0, 1], [1, 2], [2, 3], [3, 4]]}
result = compiler.compile(circuit, line, time_budget_s=1)
if result.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {result.status}, {result.reason}")
compiled = result.to_qiskit()
start, end = (
    result.mapping["initial_layout"],
    result.mapping["final_layout"],
)


def on_device(ops, layout):
    full = QuantumCircuit(line["n_qubits"])
    full.compose(ops, qubits=layout, inplace=True)
    return full


for seed in (1, 2):
    prepare = QuantumCircuit(3)
    prepare.unitary(random_unitary(8, seed=seed), range(3))
    want = Statevector(on_device(prepare.compose(circuit), end))
    got = Statevector(on_device(prepare, start).compose(compiled))
    # 1.0 when both agree on this input, up to a global phase
    print(round(abs(want.inner(got)), 9))
