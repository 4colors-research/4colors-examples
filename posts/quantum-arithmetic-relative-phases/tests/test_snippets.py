"""Offline tests of the post's three snippet scripts. phase_block_check.py and adder_phase_check.py are local
Qiskit simulations that call no service: they run as printed. compile_adder.py runs end to end on FIXED canned
answers (tests/canned.py: the input circuit back unchanged); nothing is compiled or sent."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def _run(name, monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / name), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_phase_block_check(monkeypatch, capsys):
    ns, out = _run("phase_block_check.py", monkeypatch, capsys)
    assert out[0] == "True 1.0"                      # safe action: the phases cancel
    safe, overlap = out[1].split()
    assert safe == "False" and float(overlap) < 1    # a Hadamard on the helper: they do not
    assert ns["block"](ns["CCXGate"](), True).count_ops()["cx"] == 1


def test_adder_phase_check(monkeypatch, capsys):
    ns, out = _run("adder_phase_check.py", monkeypatch, capsys)
    assert out == ["Cuccaro, 2 bits True 1.0", "Cuccaro, 3 bits True 1.0",
                   "Vedral-Barenco-Ekert, 2 bits True 0.559017"]
    exact, relative = ns["with_relative_phase"](ns["adder_ripple_c04"](2, kind="full"))
    assert "ccx" not in relative.count_ops() and relative.count_ops()["rccx"] == exact.count_ops()["ccx"]


def test_compile_adder(canned, monkeypatch, capsys):
    from fourcolors.quantum import compiler

    def with_depth(circuit, target=None, time_budget_s=None, **kw):   # plus a fixed, hand-written depth
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.metrics["two_qubit_depth"] = 7
        return res

    monkeypatch.setattr(compiler, "compile", with_depth)
    ns, out = _run("compile_adder.py", monkeypatch, capsys)
    assert [c["time_budget_s"] for c in canned.calls] == [1, 1]
    assert ns["target"].description["n_qubits"] == 156
    exact, relative = ns["exact"], ns["relative"]
    assert set(exact.count_ops()) <= {"ccx", "cx", "x"} and exact.count_ops()["ccx"] > 0
    assert relative.count_ops()["rccx"] == exact.count_ops()["ccx"] and "ccx" not in relative.count_ops()
    assert len(relative.data) == len(exact.data)
    # the canned answer is each input unchanged, so the counts are the input's own two-qubit gates
    n2 = exact.count_ops().get("cx", 0)
    assert out[0] == "exact Toffolis" and out[1] == str(n2)
    assert out[2] == "7"
    assert out[3] == "unverified canned test result"
    assert out[4] == "relative-phase Toffolis" and out[5] == str(n2)


def test_compile_adder_skips_a_job_without_a_circuit(canned, monkeypatch, capsys):
    from fourcolors.quantum import compiler

    def no_circuit(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.circuit, res.status, res.reason = None, "stopped", {"code": "time_limit"}
        return res

    monkeypatch.setattr(compiler, "compile", no_circuit)
    ns, out = _run("compile_adder.py", monkeypatch, capsys)
    assert out == ["exact Toffolis stopped {'code': 'time_limit'}",
                   "relative-phase Toffolis stopped {'code': 'time_limit'}"]
