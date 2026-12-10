"""End-to-end tests of the post's five code blocks (fault_checks.py, read_label.py, check_it_yourself.py,
metrics_and_verification.py, clifford_check.py).

fault_checks.py calls no service and runs as printed. The other four get fixed, hand-written compile results:
the input circuit returned unchanged, or a circuit written by hand below (moved to other wires, or deliberately
broken), with fixed metrics, labels and layouts. Nothing is compiled, and nothing opens a network connection.
"""
import runpy
from pathlib import Path

import pytest
from math import pi
from qiskit import QuantumCircuit

import canned as canned_mod  # tests/canned.py

HERE = Path(__file__).resolve().parents[1]


class FixedCompiler(canned_mod.CannedCompiler):
    """Call k returns answers[k]: "circuit" (a QuantumCircuit, or a function of the input circuit written by
    hand; absent means the input unchanged), and fixed "metrics", "mapping", "label", "reason", "exactness";
    no_circuit=True means a job stopped before a first answer."""

    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    def submit(self, circuit, target=None, time_budget_s=None, **kw):
        fixed = self.answers[len(self.calls)]
        given = fixed.get("circuit")
        self.circuit = given(circuit) if callable(given) else given
        job = super().submit(circuit, target, time_budget_s, **kw)
        r = job._r
        r.metrics.update(fixed.get("metrics", {}))
        r.mapping = fixed.get("mapping", {})
        r.verification.label = fixed.get("label", "unverified")
        r.verification.reason = fixed.get("reason", "canned test result")
        r.verification.exactness = fixed.get("exactness", "exact")
        if fixed.get("no_circuit"):
            r.circuit = None
            r.status = "stopped"
        return job


def run(name, capsys):
    runpy.run_path(str(HERE / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


@pytest.fixture(autouse=True)
def in_tmp(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


# ---- step one: plain Qiskit, no compile ------------------------------------------------------------

def test_fault_checks_print_the_post_values(capsys):
    assert run("fault_checks.py", capsys) == ["(False, True, 0.5)", "(False, True, 0.9964)"]


# ---- step three: read the returned label -----------------------------------------------------------

LABEL_ANSWER = {"metrics": {"two_qubit_gates": 40}, "label": "verified", "reason": "proved equivalent",
                "mapping": {"initial_layout": [3, 4, 5, 6, 7, 8, 9, 10], "final_layout": [3, 4, 5, 6, 7, 8, 9, 10]}}


def test_read_label_prints_label_reason_layouts_and_count(monkeypatch, capsys):
    fixed = FixedCompiler([LABEL_ANSWER]).install(monkeypatch)
    out = run("read_label.py", capsys)
    assert out == ["verified", "proved equivalent", "[3, 4, 5, 6, 7, 8, 9, 10]", "[3, 4, 5, 6, 7, 8, 9, 10]", "40"]
    call = fixed.calls[0]
    assert call["verify"] == "wait" and call["time_budget_s"] == 1 and call["n_qubits"] == 8
    assert call["target"].description["n_qubits"] == 156


def test_read_label_without_a_circuit_exits(monkeypatch, capsys):
    FixedCompiler([dict(LABEL_ANSWER, no_circuit=True)]).install(monkeypatch)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run("read_label.py", capsys)


# ---- check the returned circuit yourself ------------------------------------------------------------

def toffoli_phase(wires, n=5, drop_phase=False):
    """The post's three-qubit circuit written by hand on the given wires of a five-qubit line."""
    a, b, c = wires
    qc = QuantumCircuit(n)
    qc.h(c)
    qc.ccx(a, b, c)
    qc.h(c)
    if not drop_phase:
        qc.cp(0.7, a, c)
    return qc


def layout(wires):
    return {"initial_layout": list(wires), "final_layout": list(wires)}


@pytest.mark.parametrize("wires", [(0, 1, 2), (2, 3, 4)])
def test_own_check_accepts_a_correct_answer_on_any_wires(monkeypatch, capsys, wires):
    FixedCompiler([{"circuit": toffoli_phase(wires), "mapping": layout(wires)}]).install(monkeypatch)
    assert run("check_it_yourself.py", capsys) == ["1.0", "1.0"]


def test_own_check_rejects_a_dropped_phase_and_a_wrong_layout(monkeypatch, capsys):
    FixedCompiler([{"circuit": toffoli_phase((0, 1, 2), drop_phase=True), "mapping": layout((0, 1, 2))}]
                  ).install(monkeypatch)
    assert all(float(v) < 0.999 for v in run("check_it_yourself.py", capsys))
    FixedCompiler([{"circuit": toffoli_phase((2, 3, 4)), "mapping": layout((0, 1, 2))}]).install(monkeypatch)
    assert all(float(v) < 0.999 for v in run("check_it_yourself.py", capsys))


# ---- read metrics and verification together ---------------------------------------------------------

def with_extra_rz(qc):
    """The input circuit with one extra rz(0) written at the end: the same operation, different text."""
    out = qc.copy()
    out.rz(0, 0)
    return out


QFT_METRICS = {"two_qubit_gates": 26, "two_qubit_depth": 19}


def test_metrics_and_verification_side_by_side(monkeypatch, capsys):
    fixed = FixedCompiler([
        {"metrics": QFT_METRICS, "label": "verified", "exactness": "exact"},
        {"circuit": with_extra_rz, "metrics": QFT_METRICS, "label": "verified", "exactness": "exact"},
    ]).install(monkeypatch)
    out = run("metrics_and_verification.py", capsys)
    assert out == ["exact 26 19", "exact verified", "exact exact",
                   "per_block 26 19", "per_block verified", "per_block exact", "False"]
    assert [c["approximation_mode"] for c in fixed.calls] == ["exact", "per_block"]
    assert all(c["verify"] == "wait" and c["n_qubits"] == 5 for c in fixed.calls)


def test_metrics_identical_texts_compare_equal(monkeypatch, capsys):
    FixedCompiler([{"metrics": QFT_METRICS}, {"metrics": QFT_METRICS, "label": "approximate",
                                              "exactness": "approximated"}]).install(monkeypatch)
    out = run("metrics_and_verification.py", capsys)
    assert out[4:] == ["per_block approximate", "per_block approximated", "True"]


# ---- step five: Clifford angles ---------------------------------------------------------------------

N = 60
IDENTITY = {"initial_layout": list(range(N)), "final_layout": list(range(N))}


def swapped_layers(qc):
    """The ansatz written by hand with its two ZZ layers' parameters swapped (a deliberate compile error),
    using the input's own parameter objects."""
    beta0, beta1, gamma0, gamma1 = sorted(qc.parameters, key=lambda p: p.name)
    out = QuantumCircuit(N)
    out.h(range(N))
    for g, b in ((gamma1, beta0), (gamma0, beta1)):
        for i in range(N):
            out.rzz(g, i, (i + 1) % N)
        out.rx(b, range(N))
    return out


def test_clifford_check_accepts_the_input_returned_unchanged(monkeypatch, capsys):
    fixed = FixedCompiler([{"mapping": IDENTITY, "reason": "60 active qubits: wider than the check covers"}]
                          ).install(monkeypatch)
    out = run("clifford_check.py", capsys)
    assert out == ["['beta[0]', 'beta[1]', 'gamma[0]', 'gamma[1]']", "unverified",
                   "60 active qubits: wider than the check covers", "[True, True, True]"]
    assert fixed.calls[0]["n_qubits"] == N and fixed.calls[0]["time_budget_s"] == 5
    assert fixed.calls[0]["target"]["couplers"] == [[i, i + 1] for i in range(N - 1)]


def test_clifford_check_catches_swapped_parameters(monkeypatch, capsys):
    FixedCompiler([{"circuit": swapped_layers, "mapping": IDENTITY}]).install(monkeypatch)
    out = run("clifford_check.py", capsys)
    # the first two bindings tell the layers apart; at the third, the swap happens to give the same operation
    assert out[-1] == "[False, False, True]"


def test_clifford_check_catches_a_wrong_final_layout(monkeypatch, capsys):
    shifted = {"initial_layout": list(range(N)), "final_layout": list(range(1, N)) + [0]}
    FixedCompiler([{"mapping": shifted}]).install(monkeypatch)
    assert run("clifford_check.py", capsys)[-1] == "[False, False, False]"
