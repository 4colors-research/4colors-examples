# Gate count, depth and the cost of a quantum circuit: Steps two to four
# https://4colors-research.com/insights/quantum-gate-count-and-depth/

# --- post block 1 ---
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler, targets

n = 12
circuit = QuantumCircuit(n)
circuit.h(range(n))
for step in (1, 3):
    for i in range(n):
        circuit.rzz(0.4, i, (i + step) % n)

# or targets.from_qiskit(backend) for your own device
target = targets.design_lattice("heavy_hex_156_cz")

by_count = compiler.compile(circuit, target, time_budget_s=5, seed=1)
by_depth = compiler.compile(circuit, target, time_budget_s=5, seed=1,
                            options={"objective": "depth"})
for res in (by_count, by_depth):
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")

# two-qubit gates: count objective, depth objective
print(
    by_count.metrics["two_qubit_gates"], by_depth.metrics["two_qubit_gates"]
)
# two-qubit layers: count objective, depth objective
print(
    by_count.metrics["two_qubit_depth"], by_depth.metrics["two_qubit_depth"]
)
# full depth, rz included: count objective, depth objective
print(by_count.metrics["depth"], by_depth.metrics["depth"])

# --- post block 2 ---
couplers = {frozenset(c) for c in target.description["couplers"]}


def recount(res):
    qc = res.to_qiskit()  # wire i is physical qubit i of the target
    pairs = [frozenset(qc.find_bit(q).index for q in inst.qubits)
             for inst in qc.data if len(inst.qubits) == 2]
    on_target = all(p in couplers for p in pairs)
    layers = qc.depth(filter_function=lambda inst: len(inst.qubits) == 2)
    depth_no_rz = qc.depth(
        filter_function=lambda inst: inst.operation.name != "rz"
    )
    return len(pairs), layers, depth_no_rz, on_target


for name, res in (("count", by_count), ("depth", by_depth)):
    check = res.wait_verification(timeout=300)
    # two-qubit gates, two-qubit layers, depth without rz, all gates on
    # couplers
    print(name, recount(res))
    print(name, check.label)          # the equivalence check's label
    # what the check covered, in one sentence
    print(name, check.reason)

# --- post block 3 ---
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

# simulated device
backend = GenericBackendV2(
    57, coupling_map=CouplingMap.from_heavy_hex(5), seed=11
)
device = targets.from_qiskit(backend)  # its description and calibration
error = {
    frozenset(c["qubits"]): c["error"]
    for c in device.calibration["couplers"]
}


def two_qubit_error(res):
    qc = res.to_qiskit()  # wire i is physical qubit i of the target
    return sum(error[frozenset(qc.find_bit(q).index for q in inst.qubits)]
               for inst in qc.data if len(inst.qubits) == 2)


with_cal = compiler.compile(circuit, device, time_budget_s=5, seed=1)
without_cal = compiler.compile(
    circuit, device.description, time_budget_s=5, seed=1
)
for res in (with_cal, without_cal):
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")

# two-qubit gates: with, without calibration
print(
    with_cal.metrics["two_qubit_gates"],
    without_cal.metrics["two_qubit_gates"],
)
# summed two-qubit error rate: with, without calibration
print(two_qubit_error(with_cal), two_qubit_error(without_cal))
