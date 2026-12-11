# When is it worth recompiling a quantum circuit?: Step one, keep the input, the target and the result together
# https://4colors-research.com/insights/when-to-recompile-quantum-circuits/

import json

from fourcolors.quantum import compiler

circuit = """OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
cx q[2], q[3];
cx q[3], q[0];
"""
ring = [[i, (i + 1) % 6] for i in range(6)]
target = {
    "format_version": 2,
    "n_qubits": 6,
    "two_qubit_gate": "cz",
    "couplers": ring,
}

res = compiler.compile(circuit, target, time_budget_s=1)
if res.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {res.status}, {res.reason}")

record = {"input": circuit, "target": target, "compiled": res.circuit,
          "mapping": res.mapping, "engine": res.engine}
with open("ring-compile.json", "w") as f:
    json.dump(record, f, indent=2)

print(res.metrics["two_qubit_gates"])  # two-qubit gates on the intact ring
# the physical qubit that holds each of your qubits at the start
print(res.mapping["initial_layout"])
