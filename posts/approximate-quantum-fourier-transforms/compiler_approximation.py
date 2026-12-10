# Approximate QFT: decide which rotations to keep: Step two, compare truncation with the compiler's approximation
# https://4colors-research.com/insights/approximate-quantum-fourier-transforms/

from qiskit.synthesis import synth_qft_full
from fourcolors.quantum import compiler, targets

circuit = synth_qft_full(8)  # the exact 8-qubit QFT
target = targets.design_lattice("heavy_hex_156_cz")

for allowed in (0.0, 0.01):  # 0.0 is exact mode, the default
    res = compiler.compile(circuit, target, time_budget_s=10, seed=1, max_approximation_error=allowed)
    if res.circuit is None:  # stopped before a first answer
        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
    check = res.wait_verification(timeout=300)  # wait for the background check
    print(allowed, res.metrics["two_qubit_gates"])  # native two-qubit gates
    print(allowed, check.label, check.distance)    # approximate with a distance only if approximation was used
    print(allowed, check.reason)                   # why the label is what it is
