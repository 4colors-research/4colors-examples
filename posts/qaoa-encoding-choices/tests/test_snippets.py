"""Offline tests for the post's code blocks (starting_distribution.py, encodings.py, multi_angle.py): each script
runs end to end with the compile call answered by a FIXED canned result (tests/canned.py: the input circuit sent
back unchanged). Nothing is compiled and nothing reaches the network."""
import runpy
from pathlib import Path

import pytest
from fourcolors.quantum import compiler

HERE = Path(__file__).resolve().parents[1]


def run_script(name, monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def install(monkeypatch, canned, edit):
    """Answer each compile with the canned result, then let `edit(call_number, result)` set fixed fields."""
    def compile(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        edit(len(canned.calls), res)
        return res

    monkeypatch.setattr(compiler, "compile", compile)


def test_starting_distribution_prints_the_posts_fractions(monkeypatch, capsys):
    out = run_script("starting_distribution.py", monkeypatch, capsys)
    assert out == ["penalty 9/64 3/32", "XY 1 2/3", "binary 1 5/8"]


def test_encodings_end_to_end(canned, monkeypatch, capsys):
    counts = {1: 40, 2: 52, 3: 90}                     # fixed two-qubit counts for the three compiles
    install(monkeypatch, canned.compiler, lambda k, res: res.metrics.update(two_qubit_gates=counts[k]))
    out = run_script("encodings.py", monkeypatch, capsys)
    assert out == ["4 4",
                   "12", "2", "40", "unverified",       # one-hot with a penalty
                   "12", "2", "52", "unverified",       # one-hot with an XY mixer
                   "8", "4", "90", "unverified"]        # binary labels: products of up to four bits
    assert [(c["n_qubits"], c["time_budget_s"]) for c in canned.compiler.calls] == [(12, 10), (12, 10), (8, 10)]


def test_encodings_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status, res.reason = None, "stopped", {"code": "stopped"}

    install(monkeypatch, canned.compiler, stopped)
    with pytest.raises(RuntimeError, match="no compiled circuit"):
        run_script("encodings.py", monkeypatch, capsys)


def test_penalty_phase_layer_is_the_intended_diagonal(monkeypatch, capsys, canned):
    """add_phase on a small cost gives exp(-i gamma cost) on every basis state, up to a global phase (an exhaustive
    check on 3 bits)."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / "encodings.py"), run_name="__main__")
    capsys.readouterr()
    cost = lambda b: 3 * (sum(b) - 1) ** 2
    qc = QuantumCircuit(3)
    ns["add_phase"](qc, cost, [0, 1, 2])
    g = 0.37
    u = Operator(qc.assign_parameters({ns["gamma"]: g})).data
    want = [np.exp(-1j * g * cost([(s >> j) & 1 for j in range(3)])) for s in range(8)]
    assert np.allclose(u, np.diag(np.diag(u)))                       # diagonal
    ratio = np.diag(u) / np.array(want)                              # the constant term is a global phase
    assert np.allclose(ratio, ratio[0])


def test_multi_angle_end_to_end(canned, monkeypatch, capsys):
    install(monkeypatch, canned.compiler, lambda k, res: res.metrics.update(two_qubit_gates=8))
    out = run_script("multi_angle.py", monkeypatch, capsys)
    assert out == ["False", "2", "8", "unverified",     # standard QAOA: gamma and beta
                   "True", "8", "8", "unverified"]      # multi-angle: 4 edge angles + 4 node angles
    assert len(canned.compiler.calls) == 2


def test_multi_angle_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status, res.reason = None, "stopped", {"code": "stopped"}

    install(monkeypatch, canned.compiler, stopped)
    with pytest.raises(RuntimeError, match="no compiled circuit"):
        run_script("multi_angle.py", monkeypatch, capsys)
