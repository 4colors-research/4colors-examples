# How to measure whether a quantum circuit returns useful answers: Steps 1 to 4, compile, check the bit order, compile in the same time, build a mirror test
# https://4colors-research.com/explore/measuring-quantum-output-quality/

# --- post block 1 ---
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

secret = "110"
n = len(secret)

circuit = QuantumCircuit(n + 1, n)
circuit.x(n)
circuit.h(range(n + 1))
for qubit, bit in enumerate(reversed(secret)):
    if bit == "1":
        circuit.cx(qubit, n)
circuit.h(range(n))
circuit.measure(range(n), range(n))

target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend)
res = compiler.compile(circuit, target, time_budget_s=1)
if res.circuit is None:  # stopped before a circuit was found
    raise RuntimeError(f"no compiled circuit ({res.reason})")

print(res.metrics["two_qubit_gates"])  # native two-qubit gates on the target
print(res.metrics["depth"])            # circuit depth, every gate counted
print(res.mapping["initial_layout"])   # the device qubit that holds each of your qubits
print(res.verification.label)          # what has been checked about the answer

# --- post block 2 ---
from qiskit.primitives import StatevectorSampler

counts = StatevectorSampler().run([circuit], shots=1000).result()[0].data.c.get_counts()
print(counts)                         # ideal counts, keyed by the classical bits c[2] c[1] c[0]
print(counts.get(secret, 0) / 1000)   # success rate under your decoder: 1.0 when the bit order is right

# --- post block 3 ---
import time
from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

backend = GenericBackendV2(57, basis_gates=["cz", "rz", "sx", "x"],
                           coupling_map=CouplingMap.from_heavy_hex(5), seed=1)

start = time.perf_counter()
theirs = transpile(circuit, backend=backend, optimization_level=3, seed_transpiler=1)
qiskit_s = time.perf_counter() - start

ours = compiler.compile(circuit, targets.from_qiskit(backend), time_budget_s=max(1.0, qiskit_s))
if ours.circuit is None:
    raise RuntimeError(f"no compiled circuit ({ours.reason})")

print(qiskit_s)                         # Qiskit level 3 compile time, in seconds
print(theirs.count_ops().get("cz", 0))  # Qiskit level 3: two-qubit gates
print(ours.metrics["two_qubit_gates"])  # 4colors at the same time: two-qubit gates
print(ours.billed_s)                    # seconds billed for our compile

# --- post block 4 ---
forward = QuantumCircuit(4)
for layer in range(2):
    for q in range(4):
        forward.ry(0.3 + 0.2 * q + layer, q)
    for q in range(3):
        forward.cx(q, q + 1)

mirror = forward.compose(forward.inverse())
mirror.measure_all()  # success: every bit reads 0
res = compiler.compile(mirror, target, time_budget_s=1)
if res.circuit is None:
    raise RuntimeError(f"no compiled circuit ({res.reason})")

print(res.metrics["two_qubit_gates"])  # native two-qubit gates in the mirror test
print(res.verification.label)          # what has been checked about the answer
