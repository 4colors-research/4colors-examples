"""The post's three snippets (stop_at_target.py, stop_at_deadline.py, replay_patience.py) run end to end on FIXED,
hand-written answers from the `canned` fixture. Nothing calls the service and nothing searches: each test picks
the 0/1 answer (or the trajectory) itself."""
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


# ---- stop at a target --------------------------------------------------------------------------------

def test_target_reached_stops_the_job(canned):
    canned.solution = [1, 0]                       # by hand: energy -1, which meets the target
    g, lines = run_script("stop_at_target.py")
    assert canned.calls[0]["n"] == 2 and canned.calls[0]["time_limit_s"] == 10
    assert lines == ["running -1", "stopped", "-1", "True", "0.1"]   # stopped at once, billed only the time run


def test_target_not_reached_waits_for_the_final_result(canned):
    canned.solution = [1, 1]                       # by hand: energy -1 - 1 + 2 = 0, above the target
    _, lines = run_script("stop_at_target.py")
    assert lines == ["running 0", "finished 0", "finished", "0", "True", "10.0"]


def test_target_no_answer_raises(canned):
    canned.solution = lambda call: None            # the service found nothing
    with pytest.raises(RuntimeError, match="stopped before the first answer"):
        run_script("stop_at_target.py")


# ---- stop at a deadline, with a fallback --------------------------------------------------------------

def test_deadline_not_reached_uses_the_answer(canned):
    canned.solution = [0, 1]                       # by hand
    _, lines = run_script("stop_at_deadline.py")
    assert canned.calls[0]["time_limit_s"] == 30
    assert lines == ["finished", "[0, 1]", "30.0"]


def test_deadline_reached_stops_and_keeps_the_best(canned, monkeypatch):
    import canned as _canned
    import fourcolors

    class SlowJob(_canned.CannedJob):              # the 10 s wait runs out before the job ends
        def result(self, *a, **kw):
            raise fourcolors.WaitTimeout("canned: still running")

    canned.solution = [0, 1]
    monkeypatch.setattr(fourcolors.qubo, "submit", lambda *a, **k: SlowJob(
        fourcolors.qubo.to_model(a[0], k["linear"]), [0, 1], k["time_limit_s"], "canned-slow"))
    _, lines = run_script("stop_at_deadline.py")
    assert lines == ["stopped", "[0, 1]", "0.1"]


def test_deadline_no_answer_falls_back_to_the_previous_plan(canned):
    canned.solution = lambda call: None
    _, lines = run_script("stop_at_deadline.py")
    assert lines[1] == "[1, 0]"                    # previous_plan


# ---- test a patience rule ------------------------------------------------------------------------------

def test_patience_replay_on_three_lattices(canned):
    canned.solution = lambda call: [1] * call["n"]  # by hand: every spin up
    g, lines = run_script("replay_patience.py")
    assert len(canned.calls) == 3
    assert all(c["n"] == 1000 and c["time_limit_s"] == 10 for c in canned.calls)
    J = g["J"]
    assert len(J) == 3 * 10 ** 3 and set(J.values()) <= {-1, 1}   # three couplings per site, +1 or -1
    assert lines[0::3] == ["0 finished", "1 finished", "2 finished"]
    assert lines[1] == "2.1"                       # the one canned point is at 0.1 s, then 2 s of patience


def test_replay_patience_rule_by_hand(canned):
    canned.solution = lambda call: [1] * call["n"]
    g, _ = run_script("replay_patience.py")
    replay = g["replay_patience"]
    traj = [{"t_search_s": 0.5, "objective": -10}, {"t_search_s": 1.5, "objective": -12},
            {"t_search_s": 5.0, "objective": -13}]   # hand-written: a 3.5 s gap after 1.5 s
    assert replay(traj, patience_s=2, budget_s=10) == (3.5, -12)
    assert replay(traj, patience_s=4, budget_s=10) == (9.0, -13)
    assert replay(traj, patience_s=8, budget_s=10) == (10, -13)   # capped at the budget
    assert replay([], patience_s=2, budget_s=10) == (2.0, None)
