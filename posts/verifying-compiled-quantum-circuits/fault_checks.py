# Read a compiled circuit’s verification result: Step one, choose a check that can see the fault
# https://4colors-research.com/explore/verifying-compiled-quantum-circuits/

import numpy as np
from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def qft(n, keep):
    """Fourier transform on n qubits, keeping controlled phases up to distance `keep`."""
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, min(n, j + keep + 1)):
            qc.cp(pi / 2 ** (k - j), k, j)
    return qc


def checks(a, b):
    u, v = Operator(a).data, Operator(b).data
    exact = Operator(a).equiv(Operator(b))  # equal up to a global phase
    basis = np.allclose(abs(u) ** 2, abs(v) ** 2)  # same bit-string probabilities
    overlap = abs(np.trace(u.conj().T @ v)) / len(u)  # normalized trace overlap
    return exact, basis, round(float(overlap), 4)


toffoli, relative_phase = QuantumCircuit(3), QuantumCircuit(3)
toffoli.ccx(0, 1, 2)
relative_phase.rccx(0, 1, 2)  # Qiskit's relative-phase Toffoli

print(checks(toffoli, relative_phase))  # (False, True, 0.5): the basis test passes a wrong circuit
print(checks(qft(5, 4), qft(5, 3)))      # (False, True, 0.9964): passes a 0.99 threshold
