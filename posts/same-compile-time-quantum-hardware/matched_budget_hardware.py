# Better quantum hardware results with matched compile budgets: Reproduce, Steps 1 to 3 (compile in Qiskit's time, count correct answers, score a mirror)
# https://4colors-research.com/insights/same-compile-time-quantum-hardware/

# --- post block 1 ---
import random
import time

from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService
from fourcolors.quantum import compiler, targets

# Bernstein-Vazirani with a 47-bit hidden string
rng = random.Random(48)
secret = "".join(rng.choice("01") for _ in range(47))
n = len(secret)
circuit = QuantumCircuit(n + 1, n)
circuit.x(n)
circuit.h(range(n + 1))
for qubit, bit in enumerate(reversed(secret)):
    if bit == "1":
        circuit.cx(qubit, n)
circuit.h(range(n))
circuit.measure(range(n), range(n))

backend = QiskitRuntimeService().least_busy(
    operational=True, simulator=False
)

start = time.perf_counter()
qiskit_circuit = transpile(
    circuit, backend, optimization_level=3, seed_transpiler=1
)
qiskit_s = time.perf_counter() - start

# the device description and today's calibration
target = targets.from_qiskit(backend)
# the Python package accepts budgets from 1 s
budget_s = max(qiskit_s, 1.0)
res = compiler.compile(circuit, target, time_budget_s=budget_s)
if res.circuit is None:  # a stopped job can end without a circuit
    raise SystemExit(f"no circuit: {res.status} {res.reason}")

print(round(qiskit_s, 2))  # Qiskit level 3 compile time, in seconds
print(budget_s)            # the budget given to the Compiler, in seconds
print(
    sum(
        inst.operation.num_qubits == 2 and inst.operation.name != "barrier"
        # two-qubit gates in Qiskit's circuit
        for inst in qiskit_circuit.data
    )
)
# two-qubit gates in the Compiler's circuit
print(res.metrics["two_qubit_gates"])
# what has been checked about the Compiler's circuit
print(res.verification.label)

# --- post block 2 ---
import math

from qiskit_ibm_runtime import SamplerV2

def z(k1, n1, k2, n2):  # difference of two rates, in standard errors
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return (p2 - p1) / se if se else 0.0

sampler = SamplerV2(mode=backend)
sampler.options.dynamical_decoupling.enable = True
ours = res.to_qiskit()
# each circuit twice
job = sampler.run([qiskit_circuit, ours, qiskit_circuit, ours], shots=2000)
k = [pub.join_data().get_counts().get(secret, 0) for pub in job.result()]

# share of shots that read the hidden string: Qiskit, 4colors
print((k[0] + k[2]) / 4000, (k[1] + k[3]) / 4000)
print(z(k[0] + k[2], 4000, k[1] + k[3], 4000))      # a win needs 3 or more
# agreement between the two runs of each circuit: each at most 2
print(abs(z(k[0], 2000, k[2], 2000)), abs(z(k[1], 2000, k[3], 2000)))

# --- post block 3 ---
import numpy as np
from qiskit import ClassicalRegister
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import zz_feature_map
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import BasisTranslator

# one data point with 16 features
x = np.random.default_rng(16).uniform(0, np.pi, 16)
fm = zz_feature_map(16).assign_parameters(x)

start = time.perf_counter()
fm_qiskit = transpile(fm, backend, optimization_level=3, seed_transpiler=1)
fm_res = compiler.compile(
    fm, target, time_budget_s=max(time.perf_counter() - start, 1.0)
)
if fm_res.circuit is None:
    raise SystemExit(f"no circuit: {fm_res.status} {fm_res.reason}")

to_native = PassManager(
    [
        BasisTranslator(
            SessionEquivalenceLibrary, None, target=backend.target
        )
    ]
)

# the circuit, then its exact inverse, measured on the qubits it uses
def mirror(compiled):
    m = to_native.run(compiled.compose(compiled.inverse()))
    used = sorted(
        {m.find_bit(q).index for inst in m.data for q in inst.qubits}
    )
    m.add_register(ClassicalRegister(len(used), "m"))
    m.measure(used, m.cregs[-1])
    return m, "0" * len(used)

pubs = [mirror(fm_qiskit), mirror(fm_res.to_qiskit())]
# Qiskit, 4colors, Qiskit, 4colors
job = sampler.run([c for c, _ in pubs] * 2, shots=2000)
counts = [pub.join_data().get_counts() for pub in job.result()]
k_q = sum(counts[i].get(pubs[0][1], 0) for i in (0, 2))
k_o = sum(counts[i].get(pubs[1][1], 0) for i in (1, 3))
print(k_q / 4000, k_o / 4000)  # mirror return rate: Qiskit, 4colors
print(z(k_q, 4000, k_o, 4000))  # a win needs 3 or more
