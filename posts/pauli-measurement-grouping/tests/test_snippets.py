"""The post's two snippets end to end, with the service replaced by FIXED, hand-written groupings (tests/canned.py).
Nothing is solved or searched: each test chooses the assignment the script receives and checks what it prints."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
STRINGS = ["XX", "ZZ", "YY", "ZI", "IZ"]


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def one_hot(groups, k):
    """The 0/1 vector of a grouping: variable s * k + c is 1 when string s is in group c."""
    x = [0] * (len(groups) * k)
    for s, c in enumerate(groups):
        x[s * k + c] = 1
    return x


QWC = [0, 2, 1, 2, 2]     # {XX}, {YY}, {ZZ, ZI, IZ}
GC = [0, 0, 0, 1, 1]      # {XX, ZZ, YY}, {ZI, IZ}


def test_group_by_rule_with_valid_groupings(canned, capsys, monkeypatch):
    answers = {15: one_hot(QWC, 3), 10: one_hot(GC, 2)}
    canned.solution = lambda call: answers[call["n"]]
    out = run("group_by_rule.py", capsys, monkeypatch)
    assert out[1:4] == ["True", str(dict(zip(STRINGS, QWC))), "True"]
    assert out[5:8] == ["True", str(dict(zip(STRINGS, GC))), "True"]
    assert "'feasible': True" in out[0] and "'feasible': True" in out[4]
    # rows: 5 one-hot rows, plus one per conflict and group: 7 qubit-wise conflicts (XX, YY, ZZ pairwise; XX and YY
    # with ZI and IZ) x 3 groups, and 4 general conflicts (XX and YY with ZI and IZ) x 2 groups
    assert [c["m"] for c in canned.calls] == [5 + 7 * 3, 5 + 4 * 2]


def test_group_by_rule_rejects_a_broken_grouping(canned, capsys, monkeypatch):
    broken = {15: one_hot([0, 1, 0, 1, 1], 3), 10: one_hot(GC, 2)}   # XX and YY share a qubit-wise group
    canned.solution = lambda call: broken[call["n"]]
    out = run("group_by_rule.py", capsys, monkeypatch)
    assert out[1] == "False" and out[3] == "False"                     # both checks reject it


def test_group_by_rule_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No grouping"):
        run("group_by_rule.py", capsys, monkeypatch)


def test_fewest_groups_without_an_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None                                # the two-group search finds nothing
    out = run("fewest_groups.py", capsys, monkeypatch)
    assert out == ["3", "True", "no_feasible_found"]
    assert canned.calls[0]["n"] == 10 and canned.calls[0]["m"] == 5 + 7 * 2


def test_fewest_groups_rejects_a_broken_answer(canned, capsys, monkeypatch):
    canned.solution = one_hot([0, 1, 0, 1, 1], 2)                      # two groups: XX and YY clash
    out = run("fewest_groups.py", capsys, monkeypatch)
    assert out == ["3", "True", "False"]
