"""Offline tests of the post's three examples, end to end on FIXED canned answers: every compile returns the
input circuit unchanged (tests/canned.py) with a hand-written depth and mapping. The local checks in the scripts
(pairs met, operator equivalence, the Max-Cut bound) run as printed. Nothing is compiled or sent."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def _install(monkeypatch, canned, depth=3, no_circuit=False):
    from fourcolors.quantum import compiler

    def compile(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.metrics["two_qubit_depth"] = depth
        res.mapping = {"initial_layout": list(range(circuit.num_qubits)),
                       "final_layout": list(range(circuit.num_qubits))}
        if no_circuit:
            res.circuit, res.status = None, "stopped"
        return res

    monkeypatch.setattr(compiler, "compile", compile)


def _run(name, monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / name), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_restoring_swap_network(canned, monkeypatch, capsys):
    _install(monkeypatch, canned)
    ns, out = _run("restoring_swap_network.py", monkeypatch, capsys)
    assert out[:2] == ["True", "True"]               # every pair met; same operation as the direct layer
    direct, network = ns["direct"], ns["network"]
    assert direct.count_ops() == {"rzz": 10}
    assert network.count_ops() == {"rzz": 10, "swap": 20}          # 10 meeting swaps, 10 restoring swaps
    assert ns["labels"] == [4, 3, 2, 1, 0]
    assert [c["time_budget_s"] for c in canned.calls] == [10, 10]
    # canned answers are the inputs unchanged: their own two-qubit gate counts
    assert out[2:] == ["direct 10", "direct 3", "direct unverified",
                       "swap network 30", "swap network 3", "swap network unverified"]


def test_restoring_swap_network_stops_without_a_circuit(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, no_circuit=True)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="direct: no circuit, status stopped"):
        runpy.run_path(str(HERE / "restoring_swap_network.py"), run_name="__main__")


def test_reversed_swap_network(canned, monkeypatch, capsys):
    _install(monkeypatch, canned)
    ns, out = _run("reversed_swap_network.py", monkeypatch, capsys)
    assert out[0] == "[4, 3, 2, 1, 0]" and out[1] == "True"
    assert ns["network"].count_ops() == {"rzz": 10, "swap": 10}
    assert ns["reference"].count_ops() == {"rzz": 10, "swap": 2}
    call, = canned.calls
    assert call["time_budget_s"] == 10 and call["n_qubits"] == 5
    assert out[2:] == ["20", "[0, 1, 2, 3, 4]", "unverified"]


def test_reversed_swap_network_stops_without_a_circuit(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, no_circuit=True)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="no circuit, status stopped"):
        runpy.run_path(str(HERE / "reversed_swap_network.py"), run_name="__main__")


def test_dropped_edge_cost(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, depth=2)
    ns, out = _run("dropped_edge_cost.py", monkeypatch, capsys)
    assert out[:2] == ["5 7 3", "True"]
    cut, full, native = ns["cut"], ns["full"], ns["native"]
    assert cut((0, 1, 0, 1), full) == 3 and cut((0, 1, 1, 0), full) == 7     # hand-checked assignments
    assert ns["cost_layer"](full).count_ops() == {"rzz": 4}
    assert ns["cost_layer"](native).count_ops() == {"rzz": 3}
    assert [c["time_budget_s"] for c in canned.calls] == [10, 10]
    assert out[2:] == ["full graph 4", "full graph 2", "native subgraph 3", "native subgraph 2"]


def test_dropped_edge_cost_stops_without_a_circuit(canned, monkeypatch, capsys):
    _install(monkeypatch, canned, no_circuit=True)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="full graph: no circuit, status stopped"):
        runpy.run_path(str(HERE / "dropped_edge_cost.py"), run_name="__main__")
