# Compiler results on IBM Kingston and IBM Fez: Reproduce, Example 1 (a fixed 3 s budget) and Example 2 (a mirror within Qiskit's compile time)
# https://4colors-research.com/insights/quantum-compiler-ibm-hardware-results/

# --- post block 1 ---
import random

from qiskit import QuantumCircuit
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
# the device description and today's calibration
target = targets.from_qiskit(backend)
res = compiler.compile(circuit, target, time_budget_s=3)
if res.circuit is None:  # a stopped job can end without a circuit
    raise SystemExit(f"no circuit: {res.status} {res.reason}")

# two-qubit gates in the compiled circuit
print(res.metrics["two_qubit_gates"])
print(res.billed_s)                    # seconds the compile ran, as billed
# what has been checked about the compiled circuit
print(res.verification.label)

# --- post block 2 ---
import math
import time

import numpy as np
from qiskit import ClassicalRegister, transpile
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import zz_feature_map
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import BasisTranslator
from qiskit_ibm_runtime import SamplerV2

fm = zz_feature_map(16).assign_parameters(
    np.random.default_rng(16).uniform(0, np.pi, 16)
)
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
sampler = SamplerV2(mode=backend)
sampler.options.dynamical_decoupling.enable = True
# Qiskit, 4colors, each circuit twice
job = sampler.run([c for c, _ in pubs] * 2, shots=2000)
counts = [pub.join_data().get_counts() for pub in job.result()]
k_q = sum(counts[i].get(pubs[0][1], 0) for i in (0, 2))
k_o = sum(counts[i].get(pubs[1][1], 0) for i in (1, 3))
p_q, p_o = k_q / 4000, k_o / 4000
se = math.sqrt((p_q * (1 - p_q) + p_o * (1 - p_o)) / 4000)
# both rates 0 or both 1: no difference to measure
z = (p_o - p_q) / se if se else 0.0
print(p_q, p_o)  # mirror return rate: Qiskit level 3, 4colors
print(z)         # the difference in standard errors; we report 3 or more
