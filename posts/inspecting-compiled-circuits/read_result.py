# Reading compiled quantum circuits gate by gate: Compile and read the result, Follow your qubits, Read the verification label
# https://4colors-research.com/explore/inspecting-compiled-circuits/

# --- post block 1 ---
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

circuit = QuantumCircuit(5)
circuit.h(0)
for i in range(4):
    circuit.cx(i, i + 1)

# or targets.from_qiskit(backend)
target = targets.design_lattice("heavy_hex_156_cz")
res = compiler.compile(circuit, target, time_budget_s=1)
if res.circuit is None:
    raise SystemExit(f"no circuit: {res.status} {res.reason}")

print(res.metrics["two_qubit_gates"])   # native two-qubit gates
print(res.metrics["two_qubit_depth"])   # layers of two-qubit gates only
# device qubit that holds each of your qubits at the start
print(res.mapping["initial_layout"])
# device qubit that holds each of your qubits at the end
print(res.mapping["final_layout"])
# the equivalence check's label, often pending at first
print(res.verification.label)
print(res.to_qiskit().count_ops())      # every native operation, by name

# --- post block 2 ---
from qiskit.quantum_info import SparsePauliOp

compiled = res.to_qiskit()  # res: the fourcolors result above
# Z on your qubits 0 and 4 (Qiskit labels read right to left)
zz = SparsePauliOp("ZIIIZ")
on_device = zz.apply_layout(compiled.layout)

# device qubits the observable acts on
print(sorted(map(int, on_device.paulis[0].z.nonzero()[0])))
# where qubits 0 and 4 end: the same list
print(sorted(res.mapping["final_layout"][i] for i in (0, 4)))

# --- post block 3 ---
# fourcolors reads the job again until the label is decided
v = res.wait_verification(timeout=300)
# the final label, and one sentence on why
print(v.label, v.reason)
