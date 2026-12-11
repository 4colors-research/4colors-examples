"""Offline tests for the post's code blocks (compile_and_mirror.py, wilson_interval.py): each script runs end to
end with the compile call answered by a FIXED canned result (tests/canned.py: the input circuit sent back
unchanged, with hand-written metrics and mapping). Nothing is compiled by 4colors and nothing reaches the network.
Qiskit's transpile in step 3 is the post's own local comparison, not a stand-in for the service."""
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


def fixed_fields(k, res):
    res.metrics.update(two_qubit_gates=[2, 3, 6][k - 1], depth=9)
    res.mapping = {"initial_layout": [5, 6, 7, 8], "final_layout": [5, 6, 7, 8]}


def test_compile_and_mirror_end_to_end(canned, monkeypatch, capsys):
    install(monkeypatch, canned, fixed_fields)
    out = run_script("compile_and_mirror.py", monkeypatch, capsys)
    # step 1: the fixed answer's metrics, mapping and label
    assert out[:4] == ["2", "9", "[5, 6, 7, 8]", "unverified"]
    # step 2: the ideal simulation returns the hidden string on every shot, read in the circuit's bit order
    assert out[4] == "{'110': 1000}" and out[5] == "1.0"
    # step 3: Qiskit's time, its CZ count, our fixed count, the billed seconds of the canned result
    qiskit_s, qiskit_cz = float(out[6]), int(out[7])
    assert qiskit_s > 0 and qiskit_cz >= 2
    assert out[8:10] == ["3", "0.0"]
    # step 4: the forward circuit's reported count, then the mirror built locally from it: the inverse is appended
    # after compiling, so the mirror keeps every entangling gate (6 CX forward, 12 in the mirror)
    assert out[10:] == ["6", "12"]
    budgets = [c["time_budget_s"] for c in canned.calls]
    assert budgets[0] == 1 and budgets[2] == 1 and budgets[1] == max(1.0, qiskit_s)
    assert [c["n_qubits"] for c in canned.calls] == [4, 4, 4]


def test_reversed_decoder_reads_zero(canned, monkeypatch, capsys):
    """The bit-order check catches a reversed decoder: the reversed hidden string never appears."""
    install(monkeypatch, canned, fixed_fields)
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / "compile_and_mirror.py"), run_name="__main__")
    capsys.readouterr()
    assert ns["counts"].get(ns["secret"][::-1], 0) / 1000 == 0.0


def test_compile_and_mirror_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status, res.reason = None, "stopped", {"code": "stopped"}

    install(monkeypatch, canned, stopped)
    with pytest.raises(RuntimeError, match="no compiled circuit"):
        run_script("compile_and_mirror.py", monkeypatch, capsys)


def test_wilson_interval_prints_the_posts_intervals(monkeypatch, capsys):
    out = run_script("wilson_interval.py", monkeypatch, capsys)
    rows = [line.rsplit(" ", 3) for line in out]
    assert [r[0] for r in rows] == ["4colors", "Qiskit level 3"]
    (_, p1, lo1, hi1), (_, p2, lo2, hi2) = rows
    assert float(p1) == 0.14275 and float(p2) == 0.0455
    assert round(float(lo1), 3) == 0.132 and round(float(hi1), 3) == 0.154
    assert round(float(lo2), 3) == 0.039 and round(float(hi2), 3) == 0.052
    assert float(lo1) > float(hi2)                      # the intervals do not overlap


def test_wilson_at_the_edges(monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / "wilson_interval.py"), run_name="__main__")
    capsys.readouterr()
    low, high = ns["wilson"](0, 100)
    assert low == 0.0 and 0 < high < 0.05               # zero successes: still a nonzero upper end
    low, high = ns["wilson"](100, 100)
    assert 0.95 < low < 1 and abs(high - 1) < 1e-12
