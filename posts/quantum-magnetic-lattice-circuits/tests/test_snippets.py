"""Offline test of lattice_depth.py (the post's two Reproduce steps), end to end on FIXED canned answers: every
compile returns the input circuit unchanged (tests/canned.py) with a hand-written two-qubit depth. Nothing is
compiled or sent."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def _install(monkeypatch, canned, depth=4, no_circuit=()):
    """canned answers plus a fixed `two_qubit_depth`; (budget, seed) pairs in `no_circuit` come back stopped
    without a circuit."""
    from fourcolors.quantum import compiler

    def compile(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.metrics["two_qubit_depth"] = depth
        if (time_budget_s, kw.get("seed")) in no_circuit:
            res.circuit, res.status = None, "stopped"
        return res

    monkeypatch.setattr(compiler, "compile", compile)


def _run(monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / "lattice_depth.py"), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_lattice_model_and_both_steps(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, depth=4)
    ns, out = _run(monkeypatch, capsys)

    circuit = ns["circuit"]
    assert circuit.num_qubits == 64
    assert circuit.count_ops() == {"rzz": 112, "rx": 64}       # 2 * 8 * 7 bonds, one field rotation per site
    layers = ns["bond_layers"]
    assert [len(layer) for layer in layers] == [32, 24, 32, 24]
    bonds = [b for layer in layers for b in layer]
    assert len(set(bonds)) == 112
    for layer in layers:                                          # each layer: disjoint bonds
        used = [q for bond in layer for q in bond]
        assert len(used) == len(set(used))
    for a, b in bonds:                                            # nearest neighbors on the 8 x 8 grid
        assert (b - a == 1 and a % 8 != 7) or b - a == 8

    # step 1: one 8 s compile, seed 42; the canned answer is the input (4 layers of rzz)
    assert (canned.calls[0]["time_budget_s"], canned.calls[0]["seed"]) == (8, 42)
    assert out[:5] == ["finished", "112", "4", "4", "unverified"]
    # step 2: nine more compiles, budgets 1, 3, 8 by seeds 42-44
    assert [(c["time_budget_s"], c["seed"]) for c in canned.calls[1:]] == \
        [(b, s) for b in (1, 3, 8) for s in (42, 43, 44)]
    assert out[5:] == [f"{b} {s} 4" for b in (1, 3, 8) for s in (42, 43, 44)]


def test_step2_reports_a_job_without_a_circuit(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, depth=9, no_circuit={(3, 43)})
    ns, out = _run(monkeypatch, capsys)
    assert "3 43 stopped" in out
    assert len(out) == 5 + 9


def test_step1_stops_without_a_circuit(canned, monkeypatch, capsys):
    import pytest

    _install(monkeypatch, canned, no_circuit={(8, 42)})
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        runpy.run_path(str(HERE / "lattice_depth.py"), run_name="__main__")
