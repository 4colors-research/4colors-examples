# When relative-phase gates help quantum arithmetic: Compile an arithmetic block
# https://4colors-research.com/insights/quantum-arithmetic-relative-phases/

from qiskit import transpile
from qiskit.circuit.library import RCCXGate
from qiskit.synthesis import adder_ripple_c04
from fourcolors.quantum import compiler, targets

exact = transpile(
    adder_ripple_c04(2, kind="full"),
    basis_gates=["ccx", "cx", "x"],
    optimization_level=0,
)  # the Cuccaro adder, two bits
relative = exact.copy_empty_like()
for instr in exact.data:
    gate = RCCXGate() if instr.operation.name == "ccx" else instr.operation
    relative.append(gate, instr.qubits)

# or targets.from_qiskit(backend)
target = targets.design_lattice("heavy_hex_156_cz")
for name, adder in [
    ("exact Toffolis", exact),
    ("relative-phase Toffolis", relative),
]:
    res = compiler.compile(adder, target, time_budget_s=1)
    if res.circuit is None:  # a stopped job without a circuit
        print(name, res.status, res.reason)
        continue
    # reads the job again until the label is decided
    v = res.wait_verification(timeout=300)
    print(name)
    # native two-qubit gates after compilation
    print(res.metrics["two_qubit_gates"])
    print(res.metrics["two_qubit_depth"])  # layers of two-qubit gates
    # what the equivalence check proved, and why
    print(v.label, v.reason)
