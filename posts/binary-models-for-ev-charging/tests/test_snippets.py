"""The post's two snippets (small_site.py, must_charge.py) run end to end on FIXED, hand-written answers from the
`canned` fixture. Nothing calls the service and nothing searches: each test picks the 0/1 answer itself."""
import contextlib
import io
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run_script(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, out.getvalue().strip().splitlines()


def test_small_site_model_and_a_valid_answer(canned):
    canned.solution = [1, 0, 0, 1]                 # by hand: A on C1 in slots 0-1, C on C1 in slot 2
    g, lines = run_script("small_site.py")
    m = g["model"]
    # rows, counted by hand: 3 vehicle rows and 3 power rows (slots 0, 1, 2); no connector row, since no slot
    # has two sessions on one connector (slot 0: A-C1, B-C2; slot 1: A-C1, A-C2; slot 2: A-C2, C-C1)
    assert m.n == 4 and m.m == 3 + 3
    assert canned.calls[0]["time_limit_s"] == 1
    assert lines == ["finished", "[('A', 'C1'), ('C', 'C1')]", "14", "[4, 4, 4]", "True", "True",
                     lines[6]]
    assert "'feasible': True" in lines[6]


def test_small_site_checks_reject_a_broken_answer(canned):
    canned.solution = [1, 1, 1, 1]                 # by hand: every session, breaks the cap and the vehicle rule
    _, lines = run_script("small_site.py")
    assert lines[3] == "[7, 8, 8]"
    assert lines[4:6] == ["False", "False"]
    assert "'feasible': False" in lines[6]


def test_small_site_no_answer_raises(canned):
    canned.solution = lambda call: None            # the service found nothing
    with pytest.raises(RuntimeError, match="No solution returned"):
        run_script("small_site.py")


def test_must_charge_rows_and_both_branches(canned):
    answers = iter([[0, 1, 1, 0], None])           # by hand: B required -> A on C2 + B on C2; all three -> none
    canned.solution = lambda call: next(answers)
    g, lines = run_script("must_charge.py")
    assert lines == ["('finished', [('A', 'C2'), ('B', 'C2')], 13, True)", "('finished', 'no_feasible_found')"]
    assert [c["n"] for c in canned.calls] == [4, 4] and [c["m"] for c in canned.calls] == [6, 6]


def test_must_charge_lower_bound_and_served_check(canned, monkeypatch):
    canned.solution = [1, 0, 0, 1]                 # by hand: a schedule that leaves B out
    g, lines = run_script("must_charge.py")
    assert lines[0] == "('finished', [('A', 'C1'), ('C', 'C1')], 14, False)"   # B is required and not served
    import fourcolors

    captured = []
    real = fourcolors.qubo.solve

    def keep(model, **kw):
        captured.append(model)
        return real(model, **kw)

    monkeypatch.setattr(fourcolors.qubo, "solve", keep)
    g["plan"]({"A", "B", "C"})
    m = captured[0]
    assert not m.feasible([1, 0, 0, 1])           # C served, A served, B missing: the lo=1 row rejects it
    assert not m.feasible([0, 0, 0, 0])
