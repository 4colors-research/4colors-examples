"""The post's eleven blocks (ten_graph_models.py: the setup block and the ten models) run end to end on FIXED,
hand-written answers from the `canned` fixture. Nothing calls the service and nothing searches: each answer below
was written by hand for the post's 12-vertex graph (a ring 0-1-...-11-0 with the chords 0-6, 1-7, 2-9, 3-8, 4-10,
5-11 and 0-3)."""
import contextlib
import io
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EDGES = [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (1, 7), (2, 9), (3, 8), (4, 10), (5, 11), (0, 3)]


def run_script(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, out.getvalue().strip().splitlines()


def vertex_answer(chosen, n=12):
    return [int(v in chosen) for v in range(n)]


def edge_answer(chosen_edges):
    return [int(e in chosen_edges) for e in EDGES]


PERFECT = {(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)}     # ring edges 0, 2, 4, ..., 10
COLORING = [int(c == v % 3) for v in range(12) for c in range(3)]  # vertex v gets color v mod 3
TOUR = [int(i == t) for i in range(5) for t in range(5)]           # city i at position i

HAND = [
    [v % 2 for v in range(12)],        # Max-Cut: odd vertices on side 1
    [v % 2 for v in range(12)],        # balanced bisection: six vertices on side 1
    vertex_answer({2, 4, 6, 8, 11}),   # independent set: no two of these share an edge
    vertex_answer({0, 1, 3, 5, 7, 9, 10}),  # vertex cover: the complement of that set
    vertex_answer({0, 1}),             # clique: one edge
    vertex_answer({0, 4, 7, 9}),       # dominating set: the closed neighborhoods cover all 12 vertices
    COLORING,                          # coloring: one color per vertex
    edge_answer(PERFECT),              # maximum-weight matching: a perfect matching on the ring
    edge_answer(PERFECT),              # minimum maximal matching: the same matching, which is maximal
    TOUR,                              # traveling salesperson: cities in the listed order
]


def test_ten_models_on_hand_written_valid_answers(canned):
    canned.solution = lambda call: HAND[len(canned.calls) - 1]
    g, lines = run_script("ten_graph_models.py")
    assert lines[0] == "12 19"
    # what each model sent: variables and rows
    assert [(c["n"], c["m"]) for c in canned.calls] == [
        (12, 0), (12, 1), (12, 19), (12, 19), (12, 47), (12, 12), (36, 12), (19, 12), (19, 31), (25, 10)]
    assert all(c["time_limit_s"] == 1 and c["seed"] == 1 for c in canned.calls)
    # each block: the graph check (True on these answers), the recount next to result.objective (equal), and
    # the exact model value the script enumerates itself; independent set 5 + vertex cover 7 = 12 vertices
    assert lines == [
        "12 19",
        "15 15", "17",                    # Max-Cut: cut recounted, objective; largest cut
        "True", "15 15", "5",             # bisection
        "True", "5 5 5",                  # independent set
        "True", "7 7 7",                  # vertex cover
        "True", "2 2 2",                  # clique
        "True", "4 4 4",                  # dominating set
        "True", "5 5",                    # coloring: five clashing edges with color v mod 3
        "True", "12 12",                  # maximum-weight matching
        "True", "True", "6 6",            # minimum maximal matching
        "True [0, 2, 5, 7, 9]", "12 12", "9",   # traveling salesperson: order, length, shortest tour
    ]


def test_checks_reject_hand_written_broken_answers(canned):
    broken = list(HAND)
    broken[3] = vertex_answer(set())                # vertex cover: nothing chosen, no edge covered
    broken[4] = vertex_answer({0, 2})               # clique: 0-2 is not an edge
    broken[5] = vertex_answer({0})                  # dominating set: vertex 2 is not dominated
    broken[8] = edge_answer({(0, 1), (1, 2)})       # maximal matching: two edges share vertex 1
    canned.solution = lambda call: broken[len(canned.calls) - 1]
    _, lines = run_script("ten_graph_models.py")
    assert lines[8] == "False" and lines[10] == "False" and lines[12] == "False"   # cover, clique, domination
    assert lines[18:20] == ["False", "False"]      # not a matching, and edge 4-5 could still be added


def test_setup_solve_raises_on_no_answer(canned):
    canned.solution = lambda call: None             # the service found nothing
    with pytest.raises(RuntimeError):
        run_script("ten_graph_models.py")
