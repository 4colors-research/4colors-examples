"""End-to-end tests of count_vs_depth.py (the post's three code blocks, one program) on fixed, hand-written
compile results.

Every compile returns a small circuit written by hand below, on couplers read from the target description, with
fixed metrics and a fixed verification label. Nothing is compiled, and nothing opens a network connection
(the 57-qubit device in step four is Qiskit's offline GenericBackendV2, as in the post).
"""
import runpy
from pathlib import Path

import pytest
from fourcolors.quantum import targets
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

import canned as canned_mod  # tests/canned.py

HERE = Path(__file__).resolve().parents[1]
SCRIPT = HERE / "count_vs_depth.py"


class FixedCompiler(canned_mod.CannedCompiler):
    """Call k returns answers[k]: a hand-written circuit with fixed metrics, label and reason."""

    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    def submit(self, circuit, target=None, time_budget_s=None, **kw):
        fixed = self.answers[len(self.calls)]
        self.circuit = fixed["circuit"]
        job = super().submit(circuit, target, time_budget_s, **kw)
        job._r.metrics.update(fixed.get("metrics", {}))
        job._r.verification.label = fixed.get("label", "unverified")
        job._r.verification.reason = fixed.get("reason", "canned test result")
        if fixed.get("no_circuit"):
            job._r.circuit = None
            job._r.status = "stopped"
        return job


def disjoint_couplers(couplers, k):
    used, out = set(), []
    for a, b in couplers:
        if a not in used and b not in used:
            out.append((a, b))
            used |= {a, b}
        if len(out) == k:
            return out
    raise AssertionError("not enough disjoint couplers")


LATTICE = targets.design_lattice("heavy_hex_156_cz").description["couplers"]
DEVICE = targets.from_qiskit(GenericBackendV2(57, coupling_map=CouplingMap.from_heavy_hex(5), seed=11))
ERROR = {frozenset(c["qubits"]): c["error"] for c in DEVICE.calibration["couplers"]}


def serial_answer(n, pair):
    """rz, then three CZ on one coupler: 3 two-qubit gates, 3 layers, depth 4 with rz, 3 without."""
    qc = QuantumCircuit(n)
    qc.rz(0.1, pair[0])
    for _ in range(3):
        qc.cz(*pair)
    return qc


def parallel_answer(n, pairs):
    """Two CZ on each of three disjoint couplers, then one rz: 6 gates, 2 layers, depth 3 with rz, 2 without."""
    qc = QuantumCircuit(n)
    for _ in range(2):
        for p in pairs:
            qc.cz(*p)
    qc.rz(0.1, pairs[0][0])
    return qc


def answers(count_circuit=None):
    a, b, c = disjoint_couplers(LATTICE, 3)
    lo, hi = sorted(DEVICE.description["couplers"], key=lambda p: ERROR[frozenset(p)])[::len(ERROR) - 1]
    return [
        {"circuit": count_circuit or serial_answer(156, a),
         "metrics": {"two_qubit_gates": 3, "two_qubit_depth": 3, "depth": 4},
         "label": "verified", "reason": "proved equivalent"},
        {"circuit": parallel_answer(156, [a, b, c]),
         "metrics": {"two_qubit_gates": 6, "two_qubit_depth": 2, "depth": 3},
         "label": "unverified", "reason": "equivalent on 16 random input states (not a proof)"},
        {"circuit": serial_answer(57, lo)},          # with calibration: three gates on the best coupler
        {"circuit": serial_answer(57, hi)},          # without: three gates on the worst coupler
    ], lo, hi


def run(capsys):
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def test_both_objectives_recounted_and_calibration_scored(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    fixed_answers, lo, hi = answers()
    fixed = FixedCompiler(fixed_answers).install(monkeypatch)
    out = run(capsys)

    assert out[:3] == ["3 6", "3 2", "4 3"]                       # reported metrics, count vs depth objective
    assert out[3:9] == ["count (3, 3, 3, True)", "count verified", "count proved equivalent",
                        "depth (6, 2, 2, True)", "depth unverified",
                        "depth equivalent on 16 random input states (not a proof)"]
    assert out[9] == "3 3"                                        # two-qubit gates with and without calibration
    e_with, e_without = map(float, out[10].split())
    assert e_with == pytest.approx(3 * ERROR[frozenset(lo)])
    assert e_without == pytest.approx(3 * ERROR[frozenset(hi)])
    assert e_with < e_without

    assert [c["n_qubits"] for c in fixed.calls] == [12, 12, 12, 12]
    assert all(c["time_budget_s"] == 5 and c["seed"] == 1 for c in fixed.calls)
    assert "options" not in fixed.calls[0] and fixed.calls[1]["options"] == {"objective": "depth"}
    assert isinstance(fixed.calls[2]["target"], targets.DeviceTarget)   # description and calibration
    assert isinstance(fixed.calls[3]["target"], dict)                   # description only


def test_a_gate_off_the_couplers_is_caught(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    off = QuantumCircuit(156)
    off.cz(0, 100)                                                # not a coupler of the lattice
    assert frozenset((0, 100)) not in {frozenset(c) for c in LATTICE}
    fixed_answers, _, _ = answers(count_circuit=off)
    FixedCompiler(fixed_answers).install(monkeypatch)
    out = run(capsys)
    assert out[3] == "count (1, 1, 1, False)"


def test_no_circuit_stops_the_script(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    fixed_answers, _, _ = answers()
    fixed_answers[1]["no_circuit"] = True
    FixedCompiler(fixed_answers).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run(capsys)
