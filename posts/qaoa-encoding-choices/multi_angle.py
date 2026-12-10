# QAOA circuit design: encoding choices change the workload: More angles, same rotations
# https://4colors-research.com/insights/qaoa-encoding-choices/

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from fourcolors.quantum import compiler, targets

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
n = 4


def qaoa_layer(multi_angle):
    if multi_angle:
        gammas = ParameterVector("gamma", len(edges))
        betas = ParameterVector("beta", n)
    else:
        gammas = [Parameter("gamma")] * len(edges)
        betas = [Parameter("beta")] * n
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    for (u, v), gamma in zip(edges, gammas):
        circuit.rzz(gamma, u, v)
    for qubit, beta in zip(range(n), betas):
        circuit.rx(beta, qubit)
    return circuit


target = targets.design_lattice("heavy_hex_156_cz")  # or targets.from_qiskit(backend)

for multi_angle in (False, True):
    res = compiler.compile(qaoa_layer(multi_angle), target, time_budget_s=10)
    if res.circuit is None:  # stopped before a circuit was found
        raise RuntimeError(f"no compiled circuit ({res.reason})")
    print(multi_angle)                        # False: standard QAOA, True: multi-angle
    print(len(res.parameters))                # the angles the training loop must choose
    print(res.metrics["two_qubit_gates"])     # native two-qubit gates on the target
    print(res.verification.label)             # what has been checked about the answer
