# How much compilation time does a quantum circuit need?: Reproduce, steps one to three
# https://4colors-research.com/explore/quantum-compilation-budget-experiments/

# --- post block 1 ---
import math
import time

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import MCMTGate, ZGate, grover_operator
from qiskit_ibm_runtime.fake_provider import FakeFez

# IBM's Grover tutorial: 9 qubits, marked state 111111111, 17 Grover
# iterations
n = 9
oracle = QuantumCircuit(n)
oracle.compose(MCMTGate(ZGate(), n - 1, 1), inplace=True)
iterations = math.floor(math.pi / (4 * math.asin(math.sqrt(1 / 2**n))))
circuit = QuantumCircuit(n)
circuit.h(range(n))
circuit.compose(grover_operator(oracle).power(iterations), inplace=True)
circuit.measure_all()

# Expand to plain gates without optimizing, so both compilers start from the
# same input
plain_gates = [
    "cx",
    "u",
    "h",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "rz",
    "rx",
    "ry",
    "sx",
    "p",
    "cz",
    "swap",
    "ccx",
    "cp",
    "rzz",
]
flat = transpile(circuit, basis_gates=plain_gates, optimization_level=0)
qasm_text = qasm2.dumps(flat)
backend = FakeFez()  # IBM Fez's published description and calibration

def two_qubit_depth(qc):
    return qc.depth(lambda inst: inst.operation.num_qubits == 2)

as_text = qasm2.loads(
    qasm_text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
)
depths, total_s = [], 0.0
for seed in range(1, 6):
    for form in (flat, as_text):  # circuit object and OpenQASM text
        start = time.perf_counter()
        out = transpile(
            form,
            backend=backend,
            optimization_level=3,
            seed_transpiler=seed,
        )
        total_s += time.perf_counter() - start
        depths.append(two_qubit_depth(out))

print(iterations)   # Grover iterations in the tutorial's circuit
print(min(depths))  # Qiskit level 3: best two-qubit depth of the ten runs
# seconds the ten Qiskit runs took together on your machine
print(total_s)

# --- post block 2 ---
from fourcolors.quantum import compiler, targets

# description and calibration, read now
target = targets.from_qiskit(backend)
couplers = {frozenset(c) for c in target.description["couplers"]}
failed = {
    frozenset(c["qubits"])
    for c in (target.calibration or {}).get("couplers", [])
    if not c.get("available", True) or (c.get("error") or 0) >= 0.5
}
working = couplers - failed  # the couplers the compile may use

for budget in (1, 1.8, 10):
    for seed in (1, 2, 3, 42):
        res = compiler.compile(
            flat,
            target,
            time_budget_s=budget,
            seed=seed,
            # OpenQASM 2: Qiskit reads a long circuit
            # fast
            output_format="qasm2",
        )
        if res.circuit is None:  # stopped before a first answer
            raise SystemExit(f"no circuit: {res.status}, {res.reason}")
        compiled = res.to_qiskit()
        on_couplers = all(
            frozenset(compiled.find_bit(q).index for q in inst.qubits)
            in working
            for inst in compiled.data
            if inst.operation.num_qubits == 2
        )
        # budget in seconds and seed of this job
        print(budget, seed)
        # two-qubit depth the job returned
        print(res.metrics["two_qubit_depth"])
        # the same depth, recounted locally
        print(two_qubit_depth(compiled))
        # True when every two-qubit gate is on a working coupler
        print(on_couplers)
        # what has been checked about this circuit
        print(res.verification.label)

# --- post block 3 ---
job = compiler.submit(flat, target, time_budget_s=10, seed=1)
best = None
for res in job.incumbents():  # each better circuit, then the final result
    depth = res.metrics["two_qubit_depth"]
    best = depth if best is None else min(best, depth)
    print(depth)  # two-qubit depth of this circuit
    # your own stopping rule: here 40% below the Qiskit reference
    if best <= 0.6 * min(depths):
        job.stop()  # keeps the best circuit so far
        break

print(best)  # the lowest two-qubit depth seen in this job
