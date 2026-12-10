"""End-to-end tests of compare_graphs.py and read_compile.py (the post's two code blocks) on fixed, hand-written
compile results, plus checks of the five 16-qubit graphs the post describes.

compare_graphs.py gets the input circuit back unchanged with fixed metrics; read_compile.py gets a small CZ
circuit written by hand below. Nothing is compiled, and nothing opens a network connection.
"""
import runpy
from pathlib import Path

import networkx as nx
import pytest
from qiskit import QuantumCircuit

import canned as canned_mod  # tests/canned.py

HERE = Path(__file__).resolve().parents[1]
N = 16


class FixedCompiler(canned_mod.CannedCompiler):
    """Call k returns answer(k): "circuit" (absent: the input unchanged), fixed "metrics" and "mapping";
    no_circuit=True means a job stopped before a first answer."""

    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def submit(self, circuit, target=None, time_budget_s=None, **kw):
        fixed = self.answer(len(self.calls))
        self.circuit = fixed.get("circuit")
        job = super().submit(circuit, target, time_budget_s, **kw)
        job._r.metrics = dict(fixed.get("metrics", {}))
        job._r.mapping = fixed.get("mapping", {})
        if fixed.get("no_circuit"):
            job._r.circuit = None
            job._r.status = "stopped"
        return job


def run(name, capsys):
    runpy.run_path(str(HERE / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


@pytest.fixture(autouse=True)
def in_tmp(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


# ---- compare_graphs.py -------------------------------------------------------------------------------

def test_compare_graphs_runs_every_circuit_on_every_graph(monkeypatch, capsys):
    fixed = FixedCompiler(lambda k: {"metrics": {"two_qubit_gates": 100 + k, "two_qubit_depth": 50 + k}}
                          ).install(monkeypatch)
    out = run("compare_graphs.py", capsys)
    names = [(c, g) for c in ("Ising", "QAOA", "QFT") for g in ("line", "ring", "grid", "tree", "cell")]
    assert len(out) == 2 * len(names)
    for k, (c, g) in enumerate(names):
        assert out[2 * k] == f"{c} {g} {100 + k}"
        assert out[2 * k + 1] == f"{c} {g} {50 + k}"
    assert all(call["time_budget_s"] == 10 and call["seed"] == 1 and call["n_qubits"] == N for call in fixed.calls)
    assert all(call["target"]["two_qubit_gate"] == "cz" and call["target"]["n_qubits"] == N for call in fixed.calls)


def test_the_five_graphs_are_as_the_post_describes(monkeypatch, capsys):
    FixedCompiler(lambda k: {"metrics": {"two_qubit_gates": 0, "two_qubit_depth": 0}}).install(monkeypatch)
    ns = runpy.run_path(str(HERE / "compare_graphs.py"), run_name="__main__")
    capsys.readouterr()
    graphs = {name: nx.Graph(map(tuple, pairs)) for name, pairs in ns["graphs"].items()}
    assert {k: g.number_of_edges() for k, g in graphs.items()} == \
        {"line": 15, "ring": 16, "grid": 24, "tree": 15, "cell": 16}
    assert all(sorted(g.nodes) == list(range(N)) and nx.is_connected(g) for g in graphs.values())
    assert nx.is_tree(graphs["tree"]) and max(d for _, d in graphs["tree"].degree) == 3
    cycles = nx.cycle_basis(graphs["cell"])
    assert len(cycles) == 1 and len(cycles[0]) == 12                 # one 12-qubit cell
    assert max(d for _, d in graphs["cell"].degree) == 3
    assert sum(1 for _, d in graphs["cell"].degree if d == 1) == 4    # four pendant qubits


def test_the_circuits_have_the_post_interactions(monkeypatch, capsys):
    FixedCompiler(lambda k: {"metrics": {"two_qubit_gates": 0, "two_qubit_depth": 0}}).install(monkeypatch)
    ns = runpy.run_path(str(HERE / "compare_graphs.py"), run_name="__main__")
    capsys.readouterr()

    def pairs(qc):
        return [frozenset(qc.find_bit(q).index for q in i.qubits) for i in qc.data if len(i.qubits) == 2]

    ising, qaoa, qft = (ns["circuits"][k] for k in ("Ising", "QAOA", "QFT"))
    assert set(pairs(ising)) == {frozenset(p) for p in ns["graphs"]["grid"]} and len(pairs(ising)) == 24
    assert len(pairs(qaoa)) == 24 and all(d == 3 for _, d in nx.Graph(map(tuple, pairs(qaoa))).degree)
    assert len(pairs(qft)) == N * (N - 1) // 2


def test_compare_graphs_without_a_circuit_exits(monkeypatch, capsys):
    FixedCompiler(lambda k: {"no_circuit": True}).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run("compare_graphs.py", capsys)


# ---- read_compile.py ---------------------------------------------------------------------------------

def line_answer(pairs):
    """A hand-written 16-qubit answer: one CZ per listed pair."""
    qc = QuantumCircuit(N)
    for a, b in pairs:
        qc.cz(a, b)
    return qc


IDENTITY = {"initial_layout": list(range(N)), "final_layout": list(range(N))}


def test_read_compile_explains_the_count(monkeypatch, capsys):
    answer = {"circuit": line_answer([(0, 1), (1, 2), (2, 3)]), "metrics": {"two_qubit_gates": 3},
              "mapping": IDENTITY}
    fixed = FixedCompiler(lambda k: answer).install(monkeypatch)
    out = run("read_compile.py", capsys)
    # no-routing cost, reported count, grid pairs adjacent on the line at the start (12 of 24), final layout,
    # recount matches, every gate on a coupler
    assert out == ["48", "3", "12", str(list(range(N))), "True", "True"]
    assert fixed.calls[0]["target"]["couplers"] == [[i, i + 1] for i in range(N - 1)]
    assert fixed.calls[0]["time_budget_s"] == 10 and fixed.calls[0]["seed"] == 1


def test_read_compile_catches_a_wrong_count_and_an_off_line_gate(monkeypatch, capsys):
    answer = {"circuit": line_answer([(0, 1), (0, 4)]), "metrics": {"two_qubit_gates": 3}, "mapping": IDENTITY}
    FixedCompiler(lambda k: answer).install(monkeypatch)
    out = run("read_compile.py", capsys)
    assert out[-2:] == ["False", "False"]


def test_read_compile_without_a_circuit_exits(monkeypatch, capsys):
    FixedCompiler(lambda k: {"no_circuit": True}).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run("read_compile.py", capsys)
