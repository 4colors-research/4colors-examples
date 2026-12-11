# Why circuit families matter in compiler benchmarks: Build your own family report
# https://4colors-research.com/explore/benchmarking-quantum-circuit-families/

from statistics import median

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from fourcolors.quantum import compiler, targets

families = {
    "path": [[(i, i + 1) for i in range(n - 1)] for n in (6, 8, 10)],
    "star": [[(0, i) for i in range(1, n)] for n in (6, 8, 10)],
}

# or targets.from_qiskit(backend)
target = targets.design_lattice("heavy_hex_156_cz")
couplers = target.description["couplers"]
# the same device, for Qiskit
device = CouplingMap(couplers + [[b, a] for a, b in couplers])

for family, circuits in families.items():
    ours, ref = [], []
    for edges in circuits:
        circuit = QuantumCircuit(len(edges) + 1)
        for u, v in edges:
            circuit.rzz(0.4, u, v)
        res = compiler.compile(circuit, target, time_budget_s=5)
        if res.circuit is None:
            raise SystemExit(f"no circuit: {res.status} {res.reason}")
        ours.append(res.metrics["two_qubit_gates"])
        qk = transpile(
            circuit,
            coupling_map=device,
            basis_gates=["cz", "rz", "sx", "x"],
            optimization_level=3,
            seed_transpiler=1,
        )
        ref.append(qk.count_ops().get("cz", 0))
    ratios = [a / b for a, b in zip(ours, ref) if b > 0]
    # native two-qubit gates per circuit: 4colors, then Qiskit
    print(family, ours, ref)
    # median ratio: the typical circuit in this family
    print(median(ratios))
    # ratio of totals: the whole family run once
    print(sum(ours) / sum(ref))
