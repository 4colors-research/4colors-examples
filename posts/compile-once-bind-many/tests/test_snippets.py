"""The post's three snippets (compile_once_bind_first.py) run end to end on FIXED canned compiles: the canned
compiler hands back the input circuit unchanged, with a fixed depth. Nothing is compiled, routed or transpiled."""
import contextlib
import io
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
DEPTH = 7                                           # the fixed depth every canned result reports


def run_script(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, out.getvalue().strip().splitlines()


@pytest.fixture
def compiles(canned, monkeypatch):
    """The canned compiler, with a fixed "depth" added to each result's metrics (the script reads it)."""
    from fourcolors.quantum import compiler

    plain = canned.compiler.compile

    def with_depth(*a, **k):
        res = plain(*a, **k)
        res.metrics["depth"] = DEPTH
        return res

    monkeypatch.setattr(compiler, "compile", with_depth)
    return canned.compiler


def test_compile_once_then_bind_first(compiles):
    g, lines = run_script("compile_once_bind_first.py")
    # one symbolic compile at 10 s, one special-angle compile at 1 s, three trajectory points at 1 s each
    assert [c["time_budget_s"] for c in compiles.calls] == [10, 1, 1, 1, 1]
    assert all(c["n_qubits"] == 16 for c in compiles.calls)
    assert all(c["target"].description["n_qubits"] == 156 for c in compiles.calls)
    # QAOA p = 2 on a 3-regular 16-node graph: 24 edges, so 48 rzz gates; the canned result returns them as is
    assert len(g["graph"].edges) == 24
    assert lines[0] == "['b0', 'b1', 'g0', 'g1']"     # the four parameters kept for binding
    assert lines[1:4] == ["48", "48", "0"]            # reported count, own recount, unbound parameters left
    assert lines[4:8] == ["48", "48", str(DEPTH), "48"]
    assert lines[8:] == ["48", "48", str(DEPTH), "1", "48", "48", str(DEPTH), "2", "48", "48", str(DEPTH), "3"]
    assert len(g["bound"].parameters) == 0 and len(g["circuit"].parameters) == 4


def test_bind_by_object_gives_each_gate_its_own_angle(compiles):
    g, _ = run_script("compile_once_bind_first.py")
    native, gammas, betas = g["native"], g["gammas"], g["betas"]
    point = {gammas[0]: 0.4, gammas[1]: 0.7, betas[0]: 0.3, betas[1]: 0.1}      # the post's point
    bound = native.assign_parameters({p: point[p] for p in native.parameters})
    rzz = [float(i.operation.params[0]) for i in bound.data if i.operation.name == "rzz"]
    rx = sorted({round(float(i.operation.params[0]), 9) for i in bound.data if i.operation.name == "rx"})
    assert rzz == [0.4] * 24 + [0.7] * 24           # layer 1 then layer 2, never swapped by name order
    assert rx == [0.2, 0.6]                         # 2 * beta for each layer


def test_no_circuit_exits(canned, monkeypatch):
    from fourcolors.quantum import compiler

    monkeypatch.setattr(compiler, "compile", lambda *a, **k: SimpleNamespace(
        circuit=None, status="stopped", reason={"code": "stopped"}))   # stopped before a first answer
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run_script("compile_once_bind_first.py")
