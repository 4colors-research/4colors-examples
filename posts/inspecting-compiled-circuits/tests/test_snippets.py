"""Offline tests of the post's three snippet scripts (read_result.py, parity_block.py, parameterized_block.py).

Every compile returns a FIXED, hand-written answer: either the input circuit unchanged (tests/canned.py) or, for
the layout snippet, a small hand-written OpenQASM 3 circuit with a hand-written mapping. Nothing is compiled,
routed or sent."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]

# A hand-written "compiled" GHZ-5 on an 8-qubit device: your qubits start on device qubits 2-6, and one swap
# moves your qubit 4 from device qubit 6 to 7 before its CNOT. Written by hand for this test; nothing routed it.
GHZ_QASM = """OPENQASM 3.0;
include "stdgates.inc";
qubit[8] q;
h q[2];
cx q[2], q[3];
cx q[3], q[4];
cx q[4], q[5];
swap q[6], q[7];
cx q[5], q[7];
"""
GHZ_MAPPING = {"initial_layout": [2, 3, 4, 5, 6], "final_layout": [2, 3, 4, 5, 7]}


def _run(name, monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / name), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def _fixed_ghz_result(input_circuit):
    from fourcolors.quantum.compiler import CompileResult, Verification

    class FixedResult(CompileResult):
        def refresh(self):                      # a hand-written second read of the job: the check has decided
            self.verification = Verification(label="verified", reason="fixed test answer")
            return self

    return FixedResult(status="finished", circuit=GHZ_QASM, format="qasm3",
                       metrics={"two_qubit_gates": 7, "two_qubit_depth": 6},
                       mapping=dict(GHZ_MAPPING), verification=Verification(label="pending"),
                       target={"kind": "custom", "n_qubits": 8}, _input_circuit=input_circuit)


def test_read_result_follows_the_mapping(monkeypatch, capsys):
    from fourcolors.quantum import compiler

    calls = []

    def fixed_compile(circuit, target=None, time_budget_s=None, **kw):
        calls.append((circuit, target, time_budget_s))
        return _fixed_ghz_result(circuit)

    monkeypatch.setattr(compiler, "compile", fixed_compile)
    ns, out = _run("read_result.py", monkeypatch, capsys)

    (circuit, target, budget), = calls
    assert budget == 1 and circuit.num_qubits == 5 and circuit.count_ops() == {"h": 1, "cx": 4}
    assert target.description["n_qubits"] == 156
    assert out[0] == "7" and out[1] == "6"
    assert out[2] == "[2, 3, 4, 5, 6]" and out[3] == "[2, 3, 4, 5, 7]"
    assert out[4] == "pending"
    # post block 2: the observable on your qubits 0 and 4 lands where they END, not where they start
    assert out[6] == "[2, 7]" and out[7] == "[2, 7]"
    # post block 3: the label waited for, and its reason
    assert out[8] == "verified fixed test answer"
    assert ns["v"].label == "verified"


def test_read_result_stops_without_a_circuit(monkeypatch, capsys):
    from fourcolors.quantum import compiler

    def no_circuit(circuit, target=None, time_budget_s=None, **kw):
        res = _fixed_ghz_result(circuit)
        res.circuit, res.status, res.reason = None, "stopped", {"code": "time_limit"}
        return res

    monkeypatch.setattr(compiler, "compile", no_circuit)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        runpy.run_path(str(HERE / "read_result.py"), run_name="__main__")


def _add_fixed_fields(monkeypatch, canned, mapping):
    """The canned answer (the input, unchanged) plus a fixed, hand-written mapping: identity layouts."""
    from fourcolors.quantum import compiler

    def compile(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.mapping = dict(mapping)
        return res

    monkeypatch.setattr(compiler, "compile", compile)


def test_parity_block(canned, monkeypatch, capsys):
    _add_fixed_fields(monkeypatch, canned, {"initial_layout": [0, 1, 2, 3], "final_layout": [0, 1, 2, 3]})
    ns, out = _run("parity_block.py", monkeypatch, capsys)
    call, = canned.calls
    assert call["time_budget_s"] == 1
    assert call["target"] == {"format_version": 2, "n_qubits": 4, "two_qubit_gate": "cz",
                              "couplers": [[0, 1], [1, 2], [2, 3]]}
    block = ns["block"]
    assert block.count_ops() == {"cx": 6, "rz": 1}
    assert [tuple(block.find_bit(q).index for q in i.qubits) for i in block.data if i.operation.name == "cx"] == \
        [(0, 3), (1, 3), (2, 3), (2, 3), (1, 3), (0, 3)]
    assert out[0] == "6"                         # the canned answer is the input: its 6 two-qubit gates
    assert out[1] == out[2] == "[0, 1, 2, 3]"
    assert any("Rz(0.8)" in line for line in out)


def test_parameterized_block_accepts_a_correct_answer(canned, monkeypatch, capsys):
    ns, out = _run("parameterized_block.py", monkeypatch, capsys)
    assert out[0] == "['theta']"
    assert out[1:] == ["0.37 True", "1.91 True"]


def test_parameterized_block_rejects_a_wrong_answer(monkeypatch, capsys):
    """A hand-written wrong answer: the input with the angle doubled. The script's own check prints False."""
    from qiskit import QuantumCircuit
    import canned as _canned

    class Doubled(_canned.CannedCompiler):
        def submit(self, circuit, target=None, time_budget_s=None, **kw):
            theta = circuit.parameters[0]
            wrong = QuantumCircuit(4)
            for q in (0, 1, 2):
                wrong.cx(q, 3)
            wrong.rz(2 * theta, 3)
            for q in (2, 1, 0):
                wrong.cx(q, 3)
            self.circuit = wrong
            return super().submit(circuit, target, time_budget_s, **kw)

    Doubled().install(monkeypatch)
    ns, out = _run("parameterized_block.py", monkeypatch, capsys)
    assert out[1:] == ["0.37 False", "1.91 False"]
