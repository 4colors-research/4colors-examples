"""The post's two four-city snippets end to end, with the service replaced by FIXED, hand-written tours
(tests/canned.py). Nothing is solved or searched: each test chooses the assignment the script receives."""
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
N = 4


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def tour_bits(tour):
    """x[city * n + position] = 1 when the city is visited at that position."""
    x = [0] * (N * N)
    for t, city in enumerate(tour):
        x[city * N + t] = 1
    return x


def test_exact_rows_shortest_tour(canned, capsys, monkeypatch):
    canned.solution = tour_bits([0, 1, 2, 3])                  # 3 + 2 + 3 + 5
    out = run("tsp_exact_rows.py", capsys, monkeypatch)
    assert "'feasible': True" in out[0]
    assert out[1:] == ["True [0, 1, 2, 3]", "13 13", "13"]
    assert canned.calls[0]["n"] == 16 and canned.calls[0]["m"] == 8


def test_exact_rows_longer_tour(canned, capsys, monkeypatch):
    canned.solution = tour_bits([2, 0, 1, 3])                  # 4 + 3 + 4 + 3
    out = run("tsp_exact_rows.py", capsys, monkeypatch)
    assert out[1:] == ["True [2, 0, 1, 3]", "14 14", "13"]   # length and energy agree; enumeration says 13


def test_exact_rows_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError):
        run("tsp_exact_rows.py", capsys, monkeypatch)


def test_penalties_valid_tour(canned, capsys, monkeypatch):
    canned.solution = tour_bits([1, 2, 3, 0])                  # a rotation of the shortest tour
    out = run("tsp_penalties.py", capsys, monkeypatch)
    assert out == ["[1, 2, 3, 0]", "13 13"]                    # with the offset, energy equals length
    assert canned.calls[0]["m"] == 0                           # no rows: the rules are penalties


def test_penalties_reject_a_broken_assignment(canned, capsys, monkeypatch):
    canned.solution = tour_bits([0, 1, 1, 3])                  # city 1 twice, city 2 never
    with pytest.raises(ValueError, match="visit rule is broken"):
        run("tsp_penalties.py", capsys, monkeypatch)
