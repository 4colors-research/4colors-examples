"""The post's two steps (bv_oracle_route.py) run end to end on FIXED canned compiles: the canned compiler hands
back the input circuit unchanged, with a fixed final layout. Nothing is compiled or routed by the test.

The unchanged oracle is a star, which the bundled heavy-hex design cannot hold, so the tests give the script a
hand-written star target (every control coupled to qubit 99) in place of the bundled design. On that target the
unchanged circuit is legal, which lets the three checks be tested both ways: a valid answer passes them, and a
failed coupler or a wrong final layout fails them."""
import contextlib
import io
import random
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
N = 100
_RNG = random.Random(7)
SECRET = [_RNG.randrange(2) for _ in range(N - 1)]   # the script's own secret (seed 7)


def run_script(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, out.getvalue().strip().splitlines()


def star_target(failed=()):
    couplers = [[i, N - 1] for i in range(N - 1)]
    cal = None
    if failed:
        cal = {"couplers": [{"qubits": c, "error": 1.0 if c[0] in failed else 0.01} for c in couplers]}
    return SimpleNamespace(description={"couplers": couplers, "n_qubits": N}, calibration=cal)


@pytest.fixture
def setup(canned, monkeypatch):
    """Install the star target and a fixed final layout on every canned result; return a setter for both."""
    from fourcolors.quantum import compiler, targets

    state = {"target": star_target(), "final_layout": list(range(N))}
    monkeypatch.setattr(targets, "design_lattice", lambda name: state["target"])
    plain = canned.compile

    def with_layout(*a, **k):
        res = plain(*a, **k)
        res.mapping = {"initial_layout": list(range(N)), "final_layout": list(state["final_layout"])}
        return res

    monkeypatch.setattr(compiler, "compile", with_layout)
    return SimpleNamespace(state=state, canned=canned)


def test_valid_answer_passes_the_three_checks(setup):
    g, lines = run_script("bv_oracle_route.py")
    controls = sum(SECRET)
    call = setup.canned.calls[0]
    assert call["time_budget_s"] == 10 and call["seed"] == 1 and call["n_qubits"] == N
    assert lines[:5] == [str(controls), str(controls), "1.0", str(N - 1), "unverified"]
    assert lines[5:8] == ["True", "True", "True"]   # legality, correspondence, recount
    assert int(lines[8]) >= controls                # the Qiskit reference on the same couplers
    assert len(lines) == 9


def test_failed_coupler_fails_legality(setup):
    used = next(i for i, bit in enumerate(SECRET) if bit)    # a control the oracle uses
    setup.state["target"] = star_target(failed={used})
    _, lines = run_script("bv_oracle_route.py")
    assert lines[5:8] == ["False", "True", "True"]


def test_wrong_final_layout_fails_correspondence(setup):
    one = SECRET.index(1)
    zero = SECRET.index(0)
    layout = list(range(N))
    layout[one], layout[zero] = zero, one          # by hand: report two controls on each other's wires
    setup.state["final_layout"] = layout
    _, lines = run_script("bv_oracle_route.py")
    assert lines[5:8] == ["True", "False", "True"]


def test_no_circuit_exits(canned, monkeypatch):
    from fourcolors.quantum import compiler

    monkeypatch.setattr(compiler, "compile", lambda *a, **k: SimpleNamespace(
        circuit=None, status="stopped", reason={"code": "stopped"}))   # stopped before a first answer
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        run_script("bv_oracle_route.py")
