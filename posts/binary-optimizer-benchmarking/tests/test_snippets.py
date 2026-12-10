"""The post's two snippets end to end, with the service replaced by FIXED, hand-written answers (tests/canned.py).
Nothing is solved or searched: each test chooses the assignment the script receives and checks what it prints."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def checkerboard(side, up=1, down=-1):
    """Alternating labels on an even torus: every edge joins two different labels, so every edge is cut."""
    return [up if (v // side + v % side) % 2 == 0 else down for v in range(side * side)]


def test_toroidal_maxcut_scores_and_keeps_errors_apart(canned, capsys, monkeypatch):
    import fourcolors
    import fourcolors.qubo

    canned.solution = lambda call: None if call["seed"] == 3 else checkerboard(100)
    canned_solve = fourcolors.qubo.solve

    def solve(*a, seed=None, **kw):
        if seed == 2:                                          # a canned failed job
            raise fourcolors.JobFailed(SimpleNamespace(id="canned-2", error=SimpleNamespace(code="timeout"),
                                                       result=None))
        return canned_solve(*a, seed=seed, **kw)

    monkeypatch.setattr(fourcolors.qubo, "solve", solve)
    out = run("toroidal_maxcut.py", capsys, monkeypatch)
    seed, cut, agrees = out[0].split()
    assert seed == "1" and agrees == "True"                    # the scorer agrees with the reported energy
    assert out[1] == f"{cut} {cut} {cut}"                      # median, min, max over the one answer
    assert out[2] == "[(2, 'timeout'), (3, 'finished')]"       # the failed and empty jobs, apart from the cuts
    assert canned.calls[0]["n"] == 10_000 and canned.calls[0]["time_limit_s"] == 10


def test_toroidal_maxcut_cut_value(canned, capsys, monkeypatch):
    canned.solution = [1] * 10_000                             # all spins equal: nothing is cut
    out = run("toroidal_maxcut.py", capsys, monkeypatch)
    assert out[:3] == ["1 0 True", "2 0 True", "3 0 True"]
    assert out[3:] == ["0 0 0", "[]"]


def test_balanced_maxcut_both_arms(canned, capsys, monkeypatch):
    canned.solution = checkerboard(32, 1, 0)                   # 512 ones: balanced, every edge cut
    out = run("balanced_maxcut.py", capsys, monkeypatch)
    assert len(out) == 6
    cuts = {line.split()[-2] for line in out}
    assert len(cuts) == 1 and all(line.endswith(" True") for line in out)
    assert [line.rsplit(" ", 3)[0] for line in out] == ["exact row"] * 3 + ["penalty"] * 3
    assert [(c["n"], c["m"]) for c in canned.calls] == [(1024, 1)] * 3 + [(1024, 0)] * 3
    assert [c["seed"] for c in canned.calls] == [1, 2, 3, 1, 2, 3]


def test_balanced_maxcut_flags_an_unbalanced_answer(canned, capsys, monkeypatch):
    canned.solution = [0] * 1024                               # nobody on side 1: nothing cut, not balanced
    out = run("balanced_maxcut.py", capsys, monkeypatch)
    assert out == [f"{arm} {s} 0 False" for arm in ("exact row", "penalty") for s in (1, 2, 3)]


def test_balanced_maxcut_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    out = run("balanced_maxcut.py", capsys, monkeypatch)
    assert out == [f"{arm} {s} {{'code': 'no_feasible_found'}}" for arm in ("exact row", "penalty") for s in (1, 2, 3)]
