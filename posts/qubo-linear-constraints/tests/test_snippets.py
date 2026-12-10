"""The post's five scripts end to end on FIXED, hand-written answers (tests/canned.py): nothing is solved and
nothing calls the service. The tests check the models the scripts build, what they print for a valid answer
and a broken one, and the no-answer branch."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
SCRIPTS = ["knapsack_row.py", "knapsack_penalty.py", "portfolio_cardinality.py", "balanced_partition.py",
           "aircraft_loading.py"]


def run(script, capsys):
    g = runpy.run_path(str(HERE / script), run_name="__main__")
    return g, capsys.readouterr().out.splitlines()


# ---- Example 1: knapsack ------------------------------------------------------------------------

def test_knapsack_row_valid_answer(canned, capsys):
    canned.solution = [1, 1, 1, 0]                      # weights 2 + 3 + 5 = 10: at the capacity
    g, out = run("knapsack_row.py", capsys)
    assert g["model"].n == 4 and g["model"].m == 1 and g["model"].nnz == 0     # one row, no couplings
    assert out[:4] == ["finished", "[0, 1, 2]", "18", "True"]
    assert "'feasible': True" in out[4]
    assert canned.calls[0]["time_limit_s"] == 1


def test_knapsack_row_broken_answer_is_caught(canned, capsys):
    canned.solution = [1, 1, 1, 1]                      # weight 17 > 10
    g, out = run("knapsack_row.py", capsys)
    assert out[3] == "False" and "'feasible': False" in out[4]


def test_knapsack_penalty_model_and_check(canned, capsys):
    canned.solution = [1, 1, 1, 0, 0, 0, 0, 0]          # items 0-2, slack 0: weight exactly 10
    g, out = run("knapsack_penalty.py", capsys)
    m = g["model"]
    assert out == ["8 28", "[0, 1, 2]", "True", "18"]   # 4 items + 4 slack bits, every pair of the 8 coupled
    assert m.m == 0                                     # no rows: the penalty is all there is
    assert m.energy(canned.solution) == -18             # penalty term vanishes on a valid answer
    # slack bits reach every value from 0 to 10
    assert sorted({sum(b * s for b, s in zip(bits, g["slack"])) for bits in
                   [[(j >> t) & 1 for t in range(4)] for j in range(16)]}) == list(range(11))


def test_knapsack_penalty_broken_answer(canned, capsys):
    canned.solution = [1, 1, 1, 1, 0, 0, 0, 0]          # weight 17, over the limit
    g, out = run("knapsack_penalty.py", capsys)
    assert out[1:] == ["[0, 1, 2, 3]", "False", "29"]
    assert g["model"].energy(canned.solution) == g["A"] * 49 - 29     # (17 + 0 - 10)^2 penalty


# ---- Example 2: portfolio -----------------------------------------------------------------------

HELD = [1, 0, 0, 0, 1, 0, 1, 0]                         # assets 0, 4, 6: exactly k = 3


def test_portfolio_row_and_penalty(canned, capsys):
    canned.solution = HELD
    g, out = run("portfolio_cardinality.py", capsys)
    assert [c["m"] for c in canned.calls] == [1, 0]     # the row model, then the penalized one
    assert out[0] == "[0, 4, 6]" and out[1] == "True"
    assert float(out[2]) == pytest.approx(g["model"].energy(HELD))
    assert out[3:] == ["[0, 4, 6]", "True"]
    # on a size-k portfolio the penalty is zero, so both models give the same energy
    assert g["penalized"].energy(HELD) == pytest.approx(g["model"].energy(HELD))


def test_portfolio_penalty_wrong_size_is_caught(canned, capsys):
    four = [1, 0, 0, 0, 1, 0, 1, 1]                     # four assets
    canned.solution = lambda call: HELD if call["m"] else four
    g, out = run("portfolio_cardinality.py", capsys)
    assert out[3:] == ["[0, 4, 6, 7]", "False"]
    assert g["penalized"].energy(four) == pytest.approx(g["model"].energy(four) + 1.0)  # lam * (4 - 3)^2


# ---- Example 3: balanced partitioning -----------------------------------------------------------

def test_balanced_partition_straight_cut(canned, capsys):
    side = 30
    canned.solution = [int(c >= side // 2) for r in range(side) for c in range(side)]   # right half in part 1
    g, out = run("balanced_partition.py", capsys)
    assert out == ["1740", "404550", "450", "30"]
    assert g["model"].m == 1 and g["model"].nnz == 1740
    assert g["model"].energy(canned.solution) == 30     # the objective counts cut edges
    assert canned.calls[0]["time_limit_s"] == 5


def test_balanced_partition_unbalanced_answer(canned, capsys):
    canned.solution = [0] * 900                          # everything on one side: no cut, breaks the row
    g, out = run("balanced_partition.py", capsys)
    assert out[2:] == ["0", "0"]
    assert not g["model"].feasible(canned.solution)


# ---- Example 4: aircraft loading ----------------------------------------------------------------

def plan_vector(placement, S=6, P=10):
    x = [0] * (P * S)
    for p, s in placement:
        x[p * S + s] = 1
    return x


def test_aircraft_valid_plan(canned, capsys):
    # (pallet, position index): arms -6, 6, -4, 4, -2, 2; each pallet within its position's limit
    canned.solution = plan_vector([(0, 0), (7, 5), (3, 1), (5, 4), (1, 2), (2, 3)])
    g, out = run("aircraft_loading.py", capsys)
    assert g["model"].n == 60 and g["model"].m == 10 + 6 + 6 + 1
    assert out == ["[(0, -6), (1, -2), (2, 2), (3, -4), (5, 4), (7, 6)]", "10300", "-1800", "True"]


def test_aircraft_overweight_position_is_caught(canned, capsys):
    canned.solution = plan_vector([(3, 5), (7, 0)])     # 2,200 kg at a 2,000 kg position; moment 1,200 is fine
    g, out = run("aircraft_loading.py", capsys)
    assert out[2:] == ["1200", "False"]


def test_aircraft_moment_row_is_caught(canned, capsys):
    canned.solution = plan_vector([(7, 5)])             # 2,000 kg at +6 m: moment 12,000 > 2,000
    g, out = run("aircraft_loading.py", capsys)
    assert out[2:] == ["12000", "False"]


# ---- every script: the no-answer branch ---------------------------------------------------------

@pytest.mark.parametrize("script", SCRIPTS)
def test_no_answer_raises(canned, capsys, script):
    canned.solution = lambda call: None                 # the job finished with no answer
    with pytest.raises(RuntimeError, match="no_feasible_found"):
        runpy.run_path(str(HERE / script), run_name="__main__")
