# When is it worth recompiling a quantum circuit?: Step two, test whether the old circuit still runs
# https://4colors-research.com/insights/when-to-recompile-quantum-circuits/

import json

import fourcolors
from fourcolors.quantum import compiler
from qiskit import qasm3


def couplers_used(qasm_text):
    compiled = qasm3.loads(qasm_text)  # wire i is physical qubit i
    return {frozenset(compiled.find_bit(q).index for q in inst.qubits)
            for inst in compiled.data if len(inst.qubits) == 2}


with open("ring-compile.json") as f:
    record = json.load(f)

couplers = record["target"]["couplers"]
failed = min(couplers_used(record["compiled"]), key=sorted)  # a coupler the saved circuit uses
working = {frozenset(c) for c in couplers} - {failed}
calibration = {"format_version": 1, "source": "coupler failure example",
               "qubits": [{"qubit": q} for q in range(record["target"]["n_qubits"])],  # every qubit still works
               "couplers": [{"qubits": c, "available": frozenset(c) in working} for c in couplers]}

try:
    new = compiler.compile(record["input"], record["target"], time_budget_s=1, calibration=calibration)
except fourcolors.JobFailed as err:  # for example does_not_fit_target
    raise SystemExit(f"refused: {err.code}")
if new.circuit is None:  # stopped before a first answer
    raise SystemExit(f"no circuit: {new.status}, {new.reason}")

print(couplers_used(record["compiled"]) <= working)  # False: the saved circuit needs the failed coupler
print(couplers_used(new.circuit) <= working)         # True: the new circuit uses working couplers only
print(new.metrics["two_qubit_gates"])                # two-qubit gates on the ring with a failed coupler
print(new.mapping["initial_layout"])                 # where each of your qubits starts now
