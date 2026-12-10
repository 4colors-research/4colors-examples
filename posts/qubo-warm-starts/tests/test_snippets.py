"""The post's three scripts end to end, on FIXED hand-written answers from tests/canned.py. Nothing is solved."""
import contextlib
import io
import itertools
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(HERE / script), run_name="__main__")
    return out.getvalue().split("\n")[:-1]


# ---- rescore_warm_start.py ------------------------------------------------------------------------

def test_rescore_keeps_the_warm_start(canned):
    # canned answer: the warm start sent back unchanged (the retention case)
    lines = run("rescore_warm_start.py")
    assert lines == ["10", "10", "10", "0"]
    call = canned.calls[0]
    assert call["n"] == 4 and call["time_limit_s"] == 1 and call["warm_start"] == [0, 1, 0, 1]


def test_rescore_mirrored_cut_counts_as_no_move(canned):
    canned.solution = [1, 0, 1, 0]                        # the same cut, every vertex flipped
    assert run("rescore_warm_start.py") == ["10", "10", "10", "0"]


def test_rescore_objective_is_the_cut_on_every_assignment(canned):
    """The QUBO the script builds scores each of the 16 hand-listed sides as the plain cut value."""
    edges = {(0, 1): 3, (1, 2): 2, (2, 3): 4, (0, 3): 1}
    for x in itertools.product([0, 1], repeat=4):
        canned.solution = list(x)
        lines = run("rescore_warm_start.py")
        cut = sum(w for (u, v), w in edges.items() if x[u] != x[v])
        moved = sum(a != b for a, b in zip([0, 1, 0, 1], x))
        assert lines[1:] == [str(cut), str(cut), str(min(moved, 4 - moved))]


def test_rescore_no_answer(canned):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No answer"):
        run("rescore_warm_start.py")


# ---- rebalance_with_cost.py -----------------------------------------------------------------------

def test_rebalance_keeps_yesterdays_pair(canned):
    lines = run("rebalance_with_cost.py")                 # canned: the warm start (assets 0 and 1) back
    assert lines == ["[0, 1]", "14", "True"]               # 8 + 6, no change, no cost
    call = canned.calls[0]
    assert call["n"] == 4 and call["m"] == 1 and call["warm_start"] == [1, 1, 0, 0]


def test_rebalance_charges_each_change(canned):
    canned.solution = [1, 0, 1, 0]                        # swap asset 1 for asset 2: two changes
    assert run("rebalance_with_cost.py") == ["[0, 2]", "13", "True"]   # 8 + 7 - 2 * 1


def test_rebalance_rejects_a_broken_answer(canned):
    canned.solution = [1, 1, 1, 0]                        # three assets: breaks "exactly k"
    assert run("rebalance_with_cost.py")[-1] == "False"


def test_rebalance_no_answer(canned):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No answer"):
        run("rebalance_with_cost.py")


# ---- warm_vs_fresh_round.py -----------------------------------------------------------------------

def test_round_warm_job_returns_its_start(canned):
    # yesterday and the fresh search: a hand-made alternating split; the warm job: its start sent back
    canned.solution = lambda call: call["warm_start"] or [i % 2 for i in range(call["n"])]
    lines = run("warm_vs_fresh_round.py")
    assert len(lines) == 4
    assert lines[0] == lines[2]                            # retention: the warm value is the re-scored value
    assert lines[3] == "0"
    assert [(c["n"], c["seed"], c["time_limit_s"]) for c in canned.calls] == [(2000, 1, 1), (2000, 2, 1),
                                                                             (2000, 2, 1)]
    assert canned.calls[0]["warm_start"] is None and canned.calls[1]["warm_start"] is None
    assert canned.calls[2]["warm_start"] == [i % 2 for i in range(2000)]


def test_round_counts_moved_vertices(canned):
    def answer(call):
        if call["warm_start"] is None:
            return [0] * call["n"]
        return [1] * 5 + [0] * (call["n"] - 5)          # the warm job moves five vertices
    canned.solution = answer
    assert run("warm_vs_fresh_round.py")[3] == "5"


def test_round_no_answer(canned):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No answer"):
        run("warm_vs_fresh_round.py")
