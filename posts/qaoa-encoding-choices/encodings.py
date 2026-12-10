# QAOA circuit design: encoding choices change the workload: Build each encoding as a circuit, Examples 1 to 3
# https://4colors-research.com/insights/qaoa-encoding-choices/

# --- post block 2 ---
from math import acos, pi, sqrt
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from fourcolors.quantum import compiler, targets

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]  # a four-node ring
n, colors = 4, 3
gamma, beta = Parameter("gamma"), Parameter("beta")
target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend)


def add_phase(circuit, cost, qubits):
    """Apply exp(-i * gamma * cost); cost maps the bit values of `qubits` to a number."""
    k = len(qubits)
    for mask in range(1, 2 ** k):  # the coefficient of each product of bits in the cost
        weight = sum((-1) ** bin(mask ^ sub).count("1") * cost([(sub >> j) & 1 for j in range(k)])
                     for sub in range(2 ** k) if sub & mask == sub)
        on = [q for j, q in enumerate(qubits) if (mask >> j) & 1]
        if abs(weight) < 1e-12:
            continue
        if len(on) == 1:
            circuit.p(-weight * gamma, on[0])
        else:
            circuit.mcp(-weight * gamma, on[:-1], on[-1])


def compile_checked(circuit):
    res = compiler.compile(circuit, target, time_budget_s=10)
    if res.circuit is None:  # stopped before a circuit was found
        raise RuntimeError(f"no compiled circuit ({res.reason})")
    return res


print(n, len(edges))  # nodes and edges of the example graph

# --- post block 3 ---
penalty = 3
circuit = QuantumCircuit(n * colors)
circuit.h(range(n * colors))  # every pattern, valid or not, equally likely
for u, v in edges:  # cost 1 when both ends of an edge take color c
    for c in range(colors):
        add_phase(circuit, lambda b: b[0] * b[1], [3 * u + c, 3 * v + c])
for i in range(n):  # the penalty, zero exactly when one bit of node i is set
    add_phase(circuit, lambda b: penalty * (sum(b) - 1) ** 2, [3 * i, 3 * i + 1, 3 * i + 2])
circuit.rx(2 * beta, range(n * colors))  # X mixer on every qubit
res = compile_checked(circuit)
print(circuit.num_qubits)                               # logical qubits
print(max(len(gate.qubits) for gate in circuit.data))   # qubits in the widest gate before compilation
print(res.metrics["two_qubit_gates"])                   # native two-qubit gates on the target
print(res.verification.label)                           # what has been checked about the answer

# --- post block 4 ---
circuit = QuantumCircuit(n * colors)
for i in range(n):  # (|100> + |010> + |001>) / sqrt(3) on the bits a, b, c of node i
    a, b, c = 3 * i, 3 * i + 1, 3 * i + 2
    circuit.ry(2 * acos(sqrt(2 / 3)), a)  # bit a is 1 with probability 1/3
    circuit.x(a)
    circuit.cry(pi / 2, a, b)  # if a is 0, bit b is 1 with probability 1/2
    circuit.x(a)
    circuit.x(c)
    circuit.cx(a, c)
    circuit.cx(b, c)  # bit c is 1 exactly when a and b are both 0
for u, v in edges:
    for c in range(colors):
        add_phase(circuit, lambda bits: bits[0] * bits[1], [3 * u + c, 3 * v + c])
for i in range(n):  # XY mixer: exp(-i beta (XX + YY) / 2) on each pair of a node's bits
    for j, k in [(0, 1), (1, 2), (0, 2)]:
        circuit.rxx(beta, 3 * i + j, 3 * i + k)
        circuit.ryy(beta, 3 * i + j, 3 * i + k)
res = compile_checked(circuit)
print(circuit.num_qubits)                               # logical qubits
print(max(len(gate.qubits) for gate in circuit.data))   # qubits in the widest gate before compilation
print(res.metrics["two_qubit_gates"])                   # native two-qubit gates on the target
print(res.verification.label)                           # what has been checked about the answer

# --- post block 5 ---
def color(b0, b1):
    return min(b0 + 2 * b1, 2)  # b1 = 1 means color 2, whatever b0 is


circuit = QuantumCircuit(2 * n)
circuit.h(range(2 * n))  # every pattern decodes to a valid color
for u, v in edges:  # cost 1 when both ends decode to the same color
    add_phase(circuit, lambda b: color(b[0], b[1]) == color(b[2], b[3]),
              [2 * u, 2 * u + 1, 2 * v, 2 * v + 1])
circuit.rx(2 * beta, range(2 * n))
res = compile_checked(circuit)
print(circuit.num_qubits)                               # logical qubits
print(max(len(gate.qubits) for gate in circuit.data))   # qubits in the widest gate before compilation
print(res.metrics["two_qubit_gates"])                   # native two-qubit gates on the target
print(res.verification.label)                           # what has been checked about the answer
