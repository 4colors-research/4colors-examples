"""The post's three steps (paint_shop_qubo.py) run end to end on FIXED, hand-written answers from the `canned`
fixture. Nothing calls the service and nothing searches: each test picks the 0/1 answer itself."""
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


def test_steps_on_a_hand_written_answer(canned):
    canned.solution = [1] * 100                    # by hand: every car's first occurrence gets color 1
    g, lines = run_script("paint_shop_qubo.py")
    # step 1: ABACBC, checked on all eight assignments inside the script
    assert lines[0] == "2"
    assert "'001110'" in lines[1] and len(eval(lines[1])) == 4
    # step 2: one 1 s job on 100 cars, one variable per car, no rows
    assert len(canned.calls) == 1
    assert canned.calls[0]["n"] == 100 and canned.calls[0]["m"] == 0 and canned.calls[0]["time_limit_s"] == 1
    assert lines[2] == "finished"
    assert lines[3] == lines[4]                    # the recount from decoded colors equals the objective
    assert int(lines[3]) == g["count_changes"](g["paint_colors"]([1] * 100, g["occurrence"]))
    assert lines[5] == "1.0"                       # the canned job bills its time limit
    # step 3: greedy's count, recounted, then the solver's count again
    assert int(lines[6]) == g["count_changes"](g["greedy"](g["sequence"]))
    assert lines[7] == lines[3]


def test_recount_catches_a_wrong_model(canned):
    g, _ = run_script("paint_shop_qubo.py")
    paint_model, paint_colors, count_changes = g["paint_model"], g["paint_colors"], g["count_changes"]
    import fourcolors

    Q, linear, offset, occ = paint_model("ABACBC")
    good = fourcolors.qubo.to_model(Q, linear, offset=offset, n=len(linear))
    broken = fourcolors.qubo.to_model(Q, linear, offset=0, n=len(linear))       # the constant dropped
    x = [0, 1, 0]                                                                 # by hand
    assert good.energy(x) == count_changes(paint_colors(x, occ))
    assert broken.energy(x) != count_changes(paint_colors(x, occ))


def test_greedy_plan_gives_every_car_both_colors(canned):
    g, _ = run_script("paint_shop_qubo.py")
    seq = [0, 1, 0, 2, 1, 2]                       # hand-made: cars 0, 1, 2, each twice
    plan = g["greedy"](seq)
    assert plan == [0, 0, 1, 1, 1, 0]              # worked by hand: first occurrences copy the previous color
    assert g["count_changes"](plan) == 2


def test_no_answer_raises(canned):
    canned.solution = lambda call: None            # the service found nothing
    with pytest.raises(RuntimeError, match="no solution"):
        run_script("paint_shop_qubo.py")
