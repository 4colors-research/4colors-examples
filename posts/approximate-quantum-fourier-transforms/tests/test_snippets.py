"""Offline tests for the post's code blocks (truncated_qft.py, compiler_approximation.py): each script runs end
to end with the compile call answered by a FIXED canned result (tests/canned.py: the input circuit sent back
unchanged). Nothing is compiled and nothing reaches the network."""
import runpy
from pathlib import Path

import pytest
from fourcolors.quantum import compiler

HERE = Path(__file__).resolve().parents[1]


def run_script(name, monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def edit_results(monkeypatch, canned, edit):
    """Answer each compile with the canned result, then let `edit(call_number, result)` set fixed fields."""
    def compile(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        edit(len(canned.calls), res)
        return res

    monkeypatch.setattr(compiler, "compile", compile)


def test_truncated_qft_end_to_end(canned, monkeypatch, capsys):
    out = run_script("truncated_qft.py", monkeypatch, capsys)
    bound, overlap = float(out[0]), float(out[1])
    assert abs(bound - 1.9636) < 1e-3                  # the post's formula at n=16, cutoff 4, under the cap of 2
    assert 0 < overlap <= 1 + 1e-9
    # the canned answer is the input circuit: exact QFT 120 cp + 8 swaps, truncated 54 cp + 8 swaps
    assert out[2:] == ["exact 128", "exact 128", "exact unverified",
                       "truncated 62", "truncated 62", "truncated unverified"]
    assert [(c["n_qubits"], c["time_budget_s"], c["seed"]) for c in canned.calls] == [(16, 10, 1), (16, 10, 1)]


def test_truncated_qft_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status = None, "stopped"

    edit_results(monkeypatch, canned, stopped)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run_script("truncated_qft.py", monkeypatch, capsys)


def test_compiler_approximation_end_to_end(canned, monkeypatch, capsys):
    def second_is_approximate(k, res):                  # a fixed answer: the allowance used on the second call
        if k == 2:
            res.verification.label, res.verification.distance = "approximate", 0.004
            res.verification.reason = "approximation used"

    edit_results(monkeypatch, canned, second_is_approximate)
    out = run_script("compiler_approximation.py", monkeypatch, capsys)
    n2 = int(out[0].split()[1])
    assert n2 > 0
    assert out == [f"0.0 {n2}", "0.0 unverified None", "0.0 canned test result",
                   f"0.01 {n2}", "0.01 approximate 0.004", "0.01 approximation used"]
    assert [c["max_approximation_error"] for c in canned.calls] == [0.0, 0.01]
    assert all(c["n_qubits"] == 8 and c["time_budget_s"] == 10 for c in canned.calls)
