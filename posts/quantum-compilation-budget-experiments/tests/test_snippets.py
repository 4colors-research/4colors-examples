"""End-to-end tests of grover_budget_ladder.py (the post's three code blocks) on fixed, hand-written compile results.

The compile and submit calls return a small circuit written by hand below (a few CZ gates on IBM Fez couplers),
never a compiled version of the Grover circuit. The Qiskit reference in step one is the post's own code and runs
as printed on the offline FakeFez description; two tests replace its level 3 transpile with one that returns its
input unchanged, only to save time. Nothing here opens a network connection.
"""
import runpy
from pathlib import Path

import pytest
from qiskit import QuantumCircuit

import canned as canned_mod  # tests/canned.py

HERE = Path(__file__).resolve().parents[1]
SCRIPT = HERE / "grover_budget_ladder.py"


class FixedCompiler(canned_mod.CannedCompiler):
    """Every compile and submit returns the same hand-written circuit with fixed metrics."""

    def __init__(self, circuit, metrics, no_circuit=False):
        super().__init__(circuit=circuit, n_incumbents=2)
        self.metrics = metrics
        self.no_circuit = no_circuit
        self.jobs = []

    def submit(self, circuit, target=None, time_budget_s=None, **kw):
        job = super().submit(circuit, target, time_budget_s, **kw)
        job._r.metrics.update(self.metrics)
        if self.no_circuit:
            job._r.circuit = None
            job._r.status = "stopped"
        self.jobs.append(job)
        return job


def answer(pairs):
    """A hand-written 156-qubit answer: one CZ per listed pair, in order."""
    qc = QuantumCircuit(156)
    for a, b in pairs:
        qc.cz(a, b)
    return qc


def run(capsys):
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return capsys.readouterr().out.splitlines()


@pytest.fixture
def quick_qiskit(monkeypatch):
    """Level 3 transpiles return their input unchanged (saves about 20 s); level 0 runs as printed."""
    import qiskit

    real = qiskit.transpile

    def transpile(circuits, *a, optimization_level=None, **kw):
        if optimization_level == 3:
            return circuits
        return real(circuits, *a, optimization_level=optimization_level, **kw)

    monkeypatch.setattr(qiskit, "transpile", transpile)


def test_ladder_and_stream_on_a_fixed_answer(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    fixed = FixedCompiler(answer([(0, 1), (1, 2), (0, 1)]), {"two_qubit_depth": 3}).install(monkeypatch)
    out = run(capsys)

    assert out[0] == "17"                                   # Grover iterations
    assert int(out[1]) > 1000                               # Qiskit level 3 best of ten (the script's own run)
    assert float(out[2]) > 0                                # seconds the ten Qiskit runs took
    ladder = out[3:3 + 12 * 5]
    jobs = [ladder[i:i + 5] for i in range(0, len(ladder), 5)]
    assert [j[0] for j in jobs] == [f"{b} {s}" for b in (1, 1.8, 10) for s in (1, 2, 3, 42)]
    for j in jobs:
        assert j[1:] == ["3", "3", "True", "unverified"]    # reported depth, recount, on couplers, label
    assert [(c["time_budget_s"], c["seed"]) for c in fixed.calls[:12]] == \
        [(b, s) for b in (1, 1.8, 10) for s in (1, 2, 3, 42)]
    assert all(c["n_qubits"] == 9 for c in fixed.calls)     # the flat nine-qubit input was sent
    # step three: the first streamed circuit meets the stopping rule, so the job is stopped
    assert (fixed.calls[12]["time_budget_s"], fixed.calls[12]["seed"]) == (10, 1)
    assert out[3 + 60:] == ["3", "3"]
    assert fixed.jobs[-1].stop_called


def test_a_gate_on_a_failed_coupler_is_flagged(monkeypatch, tmp_path, capsys, quick_qiskit):
    monkeypatch.chdir(tmp_path)
    # (27, 28) is a coupler of the description that FakeFez's calibration marks as failed
    FixedCompiler(answer([(0, 1), (27, 28)]), {"two_qubit_depth": 1}).install(monkeypatch)
    out = run(capsys)
    ladder = out[3:3 + 60]
    assert all(ladder[i + 3] == "False" for i in range(0, 60, 5))


def test_no_circuit_stops_the_script(monkeypatch, tmp_path, capsys, quick_qiskit):
    monkeypatch.chdir(tmp_path)
    FixedCompiler(answer([(0, 1)]), {"two_qubit_depth": 1}, no_circuit=True).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run(capsys)
