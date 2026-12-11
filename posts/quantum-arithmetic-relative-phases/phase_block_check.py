# When relative-phase gates help quantum arithmetic: Check phases on a superposition
# https://4colors-research.com/insights/quantum-arithmetic-relative-phases/

from qiskit import QuantumCircuit
from qiskit.circuit.library import CCXGate, RCCXGate
from qiskit.quantum_info import Statevector


def block(gate, safe_action=True):
    circuit = QuantumCircuit(4)
    circuit.append(gate, [0, 1, 2])
    if safe_action:
        circuit.cx(2, 3)  # reads the helper as a control only
    else:
        circuit.h(2)      # changes the helper: the phases no longer cancel
    circuit.append(gate.inverse(), [0, 1, 2])
    return circuit


prep = QuantumCircuit(4)
prep.h([0, 1])
start = Statevector.from_instruction(prep)

for safe_action in (True, False):
    exact = start.evolve(block(CCXGate(), safe_action))
    relative = start.evolve(block(RCCXGate(), safe_action))
    # 1 means equal up to a global phase
    print(safe_action, round(abs(exact.inner(relative)), 6))
