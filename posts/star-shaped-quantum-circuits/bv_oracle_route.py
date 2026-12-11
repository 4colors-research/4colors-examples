# How much does routing cost in shared-target quantum circuits?: Reproduce, steps one and two
# https://4colors-research.com/insights/star-shaped-quantum-circuits/

# --- post block 1 ---
import random

from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

rng = random.Random(7)
n = 100
secret = [rng.randrange(2) for _ in range(n - 1)]

circuit = QuantumCircuit(n)  # qubits 0 to 98 are the controls, qubit 99 is the shared target
circuit.x(n - 1)
circuit.h(range(n))
for i, bit in enumerate(secret):
    if bit:
        circuit.cx(i, n - 1)
circuit.h(range(n - 1))

target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend) for your device
res = compiler.compile(circuit, target, time_budget_s=10, seed=1)
if res.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {res.status}, {res.reason}")

controls = sum(secret)
print(controls)                                   # input CNOTs: the one-bits of the secret
print(res.metrics["two_qubit_gates"])             # native two-qubit gates after routing
print(res.metrics["two_qubit_gates"] / controls)  # native two-qubit gates per input CNOT
print(res.mapping["final_layout"][n - 1])         # the physical qubit that holds the target at the end
print(res.verification.label)                     # what has been checked about the answer

# --- post block 2 ---
from qiskit import transpile
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

def working_couplers(target):
    """Couplers in the description that the calibration, if any, does not mark as failed."""
    pairs = {frozenset(c) for c in target.description["couplers"]}
    listed = (target.calibration or {}).get("couplers")
    if listed:
        pairs &= {frozenset(c["qubits"]) for c in listed
                  if c.get("available", True) and (c.get("error") or 0) < 0.5}
    return pairs

working = working_couplers(target)
compiled = res.to_qiskit()
pairs = [frozenset(compiled.find_bit(q).index for q in inst.qubits)
         for inst in compiled.data if inst.operation.num_qubits == 2]
print(all(p in working for p in pairs))  # 1. legality: True when every two-qubit gate is on a working coupler

ends = [res.mapping["final_layout"][i] for i in range(n - 1)]  # where each control ends
check = compiled.copy()
for i, q in enumerate(ends):
    check.save_probabilities([q], label=f"control {i}")  # [P(0), P(1)] on that wire
probs = AerSimulator(method="matrix_product_state").run(check).result().data()
print(all(probs[f"control {i}"][bit] > 1 - 1e-9 for i, bit in enumerate(secret)))  # 2. correspondence: True when the controls read out the secret

print(len(pairs) == res.metrics["two_qubit_gates"])  # 3. recount: True when it matches the reported count

edges = [list(p) for p in working] + [list(p)[::-1] for p in working]
reference = transpile(circuit, coupling_map=CouplingMap(edges), basis_gates=["cz", "rz", "sx", "x"],
                      optimization_level=3, seed_transpiler=1)
print(sum(inst.operation.num_qubits == 2 for inst in reference.data))  # Qiskit level 3 two-qubit gates, same couplers
