"""stem_selection.py (the post's two code blocks) end to end on FIXED, hand-written answers. Nothing is solved:
each service call gets the assignment the test chose for it."""
import runpy
from pathlib import Path

import pytest

SCRIPT = str(Path(__file__).resolve().parents[1] / "stem_selection.py")


def run_with(canned, capsys, answers):
    """Call k (0-based) of the script gets answers[k]; None means "no answer"."""
    canned.solution = lambda call: answers[len(canned.calls) - 1]
    ns = runpy.run_path(SCRIPT, run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_model_built_as_in_the_post(canned, capsys):
    ns, _ = run_with(canned, capsys, [[0, 1, 1], [0, 1, 1], [1, 0, 0]])
    assert ns["lengths"] == [5, 4, 4] and ns["mu"] == 5
    assert ns["linear"] == [-25, -6, -6]                    # c_L (k - mu)^2 - c_B k^2, by hand
    assert ns["coupling"](1, 2, 2) == -16                   # -2*4*4 = -32, crossing: + 0.5*32
    assert ns["coupling"](1, 2, 1) == -8                    # printed convention: -16 + 8
    assert ns["crosses"](ns["stems"][1], ns["stems"][2]) and not ns["crosses"](ns["stems"][0], ns["stems"][2])
    first = canned.calls[0]
    assert first["n"] == 3 and first["m"] == 9 and first["time_limit_s"] == 1   # bases 3-6 and 20-24 are shared
    assert [c["m"] for c in canned.calls[1:]] == [0, 0]     # step 2: penalty form, no rows
    assert len(canned.calls) == 3


def test_hand_written_answers_printed(canned, capsys):
    _, out = run_with(canned, capsys, [[0, 1, 1], [0, 1, 1], [1, 0, 0]])
    assert out[0] == "finished"
    assert out[1] == "[1, 2]"
    assert float(out[2]) == -28                             # -6 - 6 - 16
    assert "'feasible': True" in out[3]
    assert out[4] == "True"
    assert out[5].split()[:3] == ["code", "[1,", "2]"] and float(out[5].split()[3]) == -28
    assert float(out[6]) == 0.0                             # stems 1 and 2 share no pair with the reference
    assert out[7].split()[:2] == ["printed", "[0]"] and float(out[7].split()[2]) == -25
    assert float(out[8]) == 1.0                             # stem 0 is the reference


def test_broken_answer_rejected_by_both_checks(canned, capsys):
    # stems 0 and 1 share bases 23 and 24: the rows reject it, and step 2's assertion stops the script
    with pytest.raises(AssertionError):
        _, out = run_with(canned, capsys, [[1, 1, 0], [1, 1, 0], [1, 0, 0]])
    out = capsys.readouterr().out.splitlines()
    assert "'feasible': False" in out[3] and out[4] == "False"


def test_no_answer_branch(canned, capsys):
    with pytest.raises(RuntimeError, match="no solution"):
        run_with(canned, capsys, [None])
