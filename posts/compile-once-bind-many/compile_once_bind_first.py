# Compile a parameterized quantum circuit once or bind first?: Steps two, three and five
# https://4colors-research.com/explore/compile-once-bind-many/

# --- post block 1 ---
import networkx as nx
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from fourcolors.quantum import compiler, targets

graph = nx.random_regular_graph(3, 16, seed=16)  # 16 nodes, three neighbors each
gammas = [Parameter(f"g{k}") for k in range(2)]  # cost angles, one per layer
betas = [Parameter(f"b{k}") for k in range(2)]   # mixer angles, one per layer
circuit = QuantumCircuit(16)
circuit.h(range(16))
for gamma, beta in zip(gammas, betas):
    for i, j in graph.edges:
        circuit.rzz(gamma, i, j)
    circuit.rx(2 * beta, range(16))

target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend) for your device
symbolic = compiler.compile(circuit, target, time_budget_s=10)
if symbolic.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {symbolic.status}, {symbolic.reason}")

native = symbolic.to_qiskit()  # carries your own Parameter objects
point = {gammas[0]: 0.4, gammas[1]: 0.7, betas[0]: 0.3, betas[1]: 0.1}
bound = native.assign_parameters({p: point[p] for p in native.parameters})
recount = sum(1 for inst in bound.data if inst.operation.num_qubits == 2 and inst.operation.name != "barrier")

print(symbolic.parameters)                  # the names kept for binding, sorted by name as in circuit.parameters
print(symbolic.metrics["two_qubit_gates"])  # two-qubit gates, the same at every binding
print(recount)                              # your own count on the bound circuit: should match
print(len(bound.parameters))                # 0: every parameter received a value

# --- post block 2 ---
import math

special = {gammas[0]: math.pi, gammas[1]: math.pi, betas[0]: 0.0, betas[1]: 0.0}
bound_result = compiler.compile(circuit.assign_parameters(special), target, time_budget_s=1)
if bound_result.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {bound_result.status}, {bound_result.reason}")

compiled = bound_result.to_qiskit()
recount = sum(1 for inst in compiled.data if inst.operation.num_qubits == 2 and inst.operation.name != "barrier")

print(bound_result.metrics["two_qubit_gates"])  # two-qubit gates at these angles
print(recount)                                  # your own count: should match
print(bound_result.metrics["depth"])            # depth of the bound circuit
print(symbolic.metrics["two_qubit_gates"])      # the symbolic circuit, for comparison

# --- post block 3 ---
import math
import random

rng = random.Random(5)
points = [[rng.uniform(-math.pi, math.pi) for _ in range(4)] for _ in range(3)]  # your trajectory here

requested_s = 0
for values in points:
    point = dict(zip(gammas + betas, values))
    res = compiler.compile(circuit.assign_parameters(point), target, time_budget_s=1)
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
    requested_s += 1
    print(res.metrics["two_qubit_gates"])       # bound compile at this point
    print(symbolic.metrics["two_qubit_gates"])  # compile once, bound at the same point
    print(res.metrics["depth"])                 # depth of the bound compile
    print(requested_s)                          # cumulative bind-first budget, in seconds
