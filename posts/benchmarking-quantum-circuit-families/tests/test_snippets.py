"""Offline tests for the post's code block (family_report.py): the script runs end to end with the compile call
answered by a FIXED canned result (tests/canned.py: the input circuit sent back unchanged, with hand-written
two-qubit counts). Nothing is compiled by 4colors and nothing reaches the network. Qiskit's transpile is the
post's own local reference, not a stand-in for the service."""
import ast
import runpy
from pathlib import Path
from statistics import median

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


FIXED = [5, 7, 9, 12, 20, 28]                          # hand-written two-qubit counts, one per compile


def test_family_report_end_to_end(canned, monkeypatch, capsys):
    install(monkeypatch, canned, lambda k, res: res.metrics.update(two_qubit_gates=FIXED[k - 1]))
    out = run_script("family_report.py", monkeypatch, capsys)
    assert len(out) == 6
    for i, family in enumerate(("path", "star")):
        name, rest = out[3 * i].split(" ", 1)
        assert name == family
        ours, ref = ast.literal_eval(rest.replace("] [", "], ["))
        assert ours == FIXED[3 * i:3 * i + 3]
        assert len(ref) == 3 and all(r > 0 for r in ref)
        ratios = [a / b for a, b in zip(ours, ref)]
        assert float(out[3 * i + 1]) == pytest.approx(median(ratios))
        assert float(out[3 * i + 2]) == pytest.approx(sum(ours) / sum(ref))
    assert [(c["n_qubits"], c["time_budget_s"]) for c in canned.calls] == \
        [(6, 5), (8, 5), (10, 5), (6, 5), (8, 5), (10, 5)]


def test_family_report_circuits(canned, monkeypatch, capsys):
    """A path of n qubits and a star of n qubits both carry n - 1 interactions; the star's all share qubit 0."""
    sent = []

    def keep(k, res):
        sent.append(res.to_qiskit())

    install(monkeypatch, canned, keep)
    run_script("family_report.py", monkeypatch, capsys)
    for qc in sent:
        assert qc.count_ops()["rzz"] == qc.num_qubits - 1
    star = sent[3:]
    for qc in star:
        assert all(qc.find_bit(g.qubits[0]).index == 0 for g in qc.data)


def test_family_report_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status, res.reason = None, "stopped", {"code": "stopped"}

    install(monkeypatch, canned, stopped)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run_script("family_report.py", monkeypatch, capsys)
