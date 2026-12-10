"""Offline tests for the post's code blocks (compile_packing.py, qiskit_baseline.py, prefix_search.py): each script
runs end to end with the compile call answered by a FIXED, hand-written result (tests/canned.py). Nothing is
compiled by 4colors and nothing reaches the network. Qiskit's transpile in qiskit_baseline.py is the post's own
local baseline, not a stand-in for the service."""
import runpy
import time
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler

import canned as _canned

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


def on_couplers():
    """A fixed, hand-written 'compiled' circuit: two-qubit gates only on heavy-hex couplers (0,1), (1,2), (2,3)."""
    qc = QuantumCircuit(8)
    qc.cz(0, 1)
    qc.cz(1, 2)
    qc.rz(0.1, 2)
    qc.cz(2, 3)
    qc.cz(0, 1)
    return qc                                           # two-qubit depth 3


def test_compile_packing_end_to_end(monkeypatch, capsys):
    canned = _canned.CannedCompiler(circuit=on_couplers()).install(monkeypatch)
    install(monkeypatch, canned, lambda k, res: res.metrics.update(two_qubit_depth=3))
    out = run_script("compile_packing.py", monkeypatch, capsys)
    assert out == ["3 3", "unverified", "3 3", "unverified", "3", "True"]
    assert [(c["n_qubits"], c["time_budget_s"], c["seed"], c["objective"]) for c in canned.calls] == \
        [(8, 10, 1, "depth")] * 2


def test_compile_packing_rejects_gate_off_the_couplers(monkeypatch, capsys):
    bad = QuantumCircuit(8)
    bad.cz(0, 5)                                        # (0, 5) is not a coupler of the target
    canned = _canned.CannedCompiler(circuit=bad).install(monkeypatch)
    install(monkeypatch, canned, lambda k, res: res.metrics.update(two_qubit_depth=1))
    with pytest.raises(AssertionError):
        run_script("compile_packing.py", monkeypatch, capsys)


def test_compile_packing_no_answer(canned, monkeypatch, capsys):
    def stopped(k, res):
        res.circuit, res.status = None, "stopped"

    install(monkeypatch, canned, stopped)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run_script("compile_packing.py", monkeypatch, capsys)


def test_qiskit_baseline_end_to_end(canned, monkeypatch, capsys):
    clock = iter([0.0, 0.0, 11.0])                     # one Qiskit compile fits, then the 10 s are spent
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock, 100.0))
    install(monkeypatch, canned, lambda k, res: res.metrics.update(two_qubit_depth=7))
    out = run_script("qiskit_baseline.py", monkeypatch, capsys)
    assert out[0] == "1"                                # Qiskit compiles in the window
    assert int(out[1]) > 0                              # Qiskit's own two-qubit depth, computed locally
    assert out[2] == "7"
    assert [(c["n_qubits"], c["time_budget_s"], c["objective"]) for c in canned.calls] == [(8, 10, "depth")]


def test_prefix_search_end_to_end(canned, monkeypatch, capsys):
    # fixed depths per compile call; probe k compiles calls 2k-1 and 2k
    depths = [10, 5, 20, 8, 30, 12, 50, 9, 35, 20, 45, 1, 60, 3, 70, 2]
    operators = []                                      # operators in each circuit sent (6 CNOTs per operator)

    def edit(k, res):
        operators.append(res.to_qiskit().count_ops().get("cx", 0) // 6)
        res.metrics.update(two_qubit_depth=depths[k - 1])

    install(monkeypatch, canned, edit)
    out = run_script("prefix_search.py", monkeypatch, capsys)
    assert out == ["1 10", "2 20", "3 30", "4 50", "5 35", "6 45", "7 60", "8 70", "5"]  # 5 fits after 4 broke
    assert len(canned.calls) == 16 and all(c["time_budget_s"] == 1 for c in canned.calls)
    # prefix k is dealt to the two circuits in ranked order: ceil(k/2) operators in circuit 0, floor(k/2) in 1
    assert operators == [n for k in range(1, 9) for n in ((k + 1) // 2, k // 2)]


def test_prefix_search_nothing_fits(canned, monkeypatch, capsys):
    install(monkeypatch, canned, lambda k, res: res.metrics.update(two_qubit_depth=41))
    out = run_script("prefix_search.py", monkeypatch, capsys)
    assert out[-1] == "0"
