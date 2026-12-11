# Reading compiled quantum circuits gate by gate: Debug parameterized circuits
# https://4colors-research.com/explore/inspecting-compiled-circuits/

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator
from fourcolors.quantum import compiler

theta = Parameter("theta")
block = QuantumCircuit(4)
for q in (0, 1, 2):
    block.cx(q, 3)
block.rz(theta, 3)
for q in (2, 1, 0):
    block.cx(q, 3)

line = {"format_version": 2, "n_qubits": 4, "two_qubit_gate": "cz",
        "couplers": [[0, 1], [1, 2], [2, 3]]}
res = compiler.compile(block, line, time_budget_s=1)
if res.circuit is None:
    raise SystemExit(f"no circuit: {res.status} {res.reason}")
compiled = res.to_qiskit()

print(res.parameters)  # the names to bind, in your circuit's order
# generic angles, not 0 or a multiple of a quarter turn
for value in (0.37, 1.91):
    ours = Operator.from_circuit(compiled.assign_parameters({theta: value}))
    # True: same operation
    print(
        value, ours.equiv(Operator(block.assign_parameters({theta: value})))
    )
