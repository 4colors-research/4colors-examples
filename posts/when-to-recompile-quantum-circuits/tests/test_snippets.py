"""End-to-end tests of compile_ring.py and recompile_failed_coupler.py (the post's two code blocks) on fixed,
hand-written compile results. Each compile returns a small CZ circuit on the six-qubit ring written below; nothing
is compiled, and nothing opens a network connection.
"""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import fourcolors
import pytest
from qiskit import QuantumCircuit

import canned as canned_mod  # tests/canned.py

HERE = Path(__file__).resolve().parents[1]


class FixedCompiler(canned_mod.CannedCompiler):
    """Call k returns answers[k]: a dict with the hand-written circuit, its mapping, and optionally
    no_circuit=True (a job stopped before a first answer) or refuse=<code> (a refused job)."""

    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    def submit(self, circuit, target=None, time_budget_s=None, **kw):
        fixed = self.answers[len(self.calls)]
        if "refuse" in fixed:
            self.calls.append({"target": target, "time_budget_s": time_budget_s, **kw})
            err = fourcolors.JobError("the circuit does not fit the target", code=fixed["refuse"])
            raise fourcolors.JobFailed(SimpleNamespace(id="canned-refused", error=err, result=None))
        self.circuit = fixed["circuit"]
        job = super().submit(circuit, target, time_budget_s, **kw)
        job._r.mapping = fixed["mapping"]
        if fixed.get("no_circuit"):
            job._r.circuit = None
            job._r.status = "stopped"
        return job


def ring_answer(pairs):
    """A hand-written answer on the six-qubit ring: H on qubit 0, then one CZ per listed pair."""
    qc = QuantumCircuit(6)
    qc.h(0)
    for a, b in pairs:
        qc.cz(a, b)
    return qc


FIRST = {"circuit": ring_answer([(0, 1), (1, 2), (2, 3), (3, 4)]),
         "mapping": {"initial_layout": [0, 1, 2, 3], "final_layout": [0, 1, 2, 3]}}
AROUND = {"circuit": ring_answer([(1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
          "mapping": {"initial_layout": [1, 2, 3, 4], "final_layout": [1, 2, 3, 4]}}


def run(name, capsys):
    runpy.run_path(str(HERE / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def test_compile_ring_saves_input_target_and_result(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    fixed = FixedCompiler([FIRST]).install(monkeypatch)
    out = run("compile_ring.py", capsys)
    assert out == ["4", "[0, 1, 2, 3]"]
    assert fixed.calls[0]["time_budget_s"] == 1 and fixed.calls[0]["n_qubits"] == 4
    record = json.loads((tmp_path / "ring-compile.json").read_text())
    assert set(record) == {"input", "target", "compiled", "mapping", "engine"}
    assert record["target"]["couplers"] == [[i, (i + 1) % 6] for i in range(6)]
    assert record["mapping"]["initial_layout"] == [0, 1, 2, 3]


def test_compile_ring_without_a_circuit_exits(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    FixedCompiler([dict(FIRST, no_circuit=True)]).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run("compile_ring.py", capsys)
    assert not (tmp_path / "ring-compile.json").exists()


def test_recompile_routes_around_the_failed_coupler(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    fixed = FixedCompiler([FIRST, AROUND]).install(monkeypatch)
    run("compile_ring.py", capsys)
    out = run("recompile_failed_coupler.py", capsys)
    assert out == ["False", "True", "5", "[1, 2, 3, 4]"]
    cal = fixed.calls[1]["calibration"]
    assert len(cal["couplers"]) == 6                          # every coupler of the ring is listed
    assert [c["qubits"] for c in cal["couplers"] if not c["available"]] == [[0, 1]]
    assert fixed.calls[1]["time_budget_s"] == 1


def test_a_new_circuit_on_the_failed_coupler_is_caught(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    FixedCompiler([FIRST, FIRST]).install(monkeypatch)        # the "new" circuit still uses (0, 1)
    run("compile_ring.py", capsys)
    out = run("recompile_failed_coupler.py", capsys)
    assert out[:2] == ["False", "False"]


def test_a_refused_recompile_exits_with_its_code(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    FixedCompiler([FIRST, {"refuse": "does_not_fit_target"}]).install(monkeypatch)
    run("compile_ring.py", capsys)
    with pytest.raises(SystemExit, match="refused: does_not_fit_target"):
        run("recompile_failed_coupler.py", capsys)
