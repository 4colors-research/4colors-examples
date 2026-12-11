# When relative-phase gates help quantum arithmetic: Two adders, two outcomes
# https://4colors-research.com/insights/quantum-arithmetic-relative-phases/

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import RCCXGate
from qiskit.quantum_info import Statevector
# Cuccaro, Vedral-Barenco-Ekert
from qiskit.synthesis import adder_ripple_c04, adder_ripple_v95


def with_relative_phase(circuit):
    exact = transpile(
        circuit, basis_gates=["ccx", "cx", "x"], optimization_level=0
    )
    relative = exact.copy_empty_like()
    for instr in exact.data:
        gate = (
            RCCXGate() if instr.operation.name == "ccx" else instr.operation
        )
        relative.append(gate, instr.qubits)
    return exact, relative


def check(circuit):
    exact, relative = with_relative_phase(circuit)
    dim = 2**exact.num_qubits
    truth = all(
        np.allclose(
            Statevector.from_int(x, dim).evolve(exact).probabilities(),
            Statevector.from_int(x, dim).evolve(relative).probabilities(),
        )
        for x in range(dim)
    )
    prep = exact.copy_empty_like()
    for reg in exact.qregs:
        if reg.name not in ("cout", "helper"):
            # a, b and carry-in in superposition; carry-out and helpers in 0
            prep.h(reg)
    start = Statevector.from_instruction(prep)
    overlap = abs(start.evolve(exact).inner(start.evolve(relative)))
    return truth, round(overlap, 6)


for name, adder in [
    ("Cuccaro, 2 bits", adder_ripple_c04(2, kind="full")),
    ("Cuccaro, 3 bits", adder_ripple_c04(3, kind="full")),
    ("Vedral-Barenco-Ekert, 2 bits", adder_ripple_v95(2, kind="full")),
]:
    truth, overlap = check(adder)
    # truth table correct on every input?, overlap with the exact adder
    print(name, truth, overlap)
