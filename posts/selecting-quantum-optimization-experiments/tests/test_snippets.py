"""The post's three scripts end to end on FIXED, hand-written answers (the `canned` fixture). Nothing is solved:
each test chooses the 0/1 answer the script receives and checks what the script builds and prints."""
import os
from pathlib import Path
import runpy

import pytest

POST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(name, capsys):
    runpy.run_path(os.path.join(POST_DIR, name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


# ---- five_cycle.py ---------------------------------------------------------------------------------

def test_five_cycle_accepts_a_hand_written_independent_set(canned, capsys):
    canned.solution = [1, 0, 1, 0, 0]                     # vertices 0 and 2: no edge between them
    out = run("five_cycle.py", capsys)
    assert canned.calls[0]["n"] == 5 and canned.calls[0]["m"] == 5      # 5 variables, one row per edge
    assert canned.calls[0]["time_limit_s"] == 1
    assert out[0] == "finished"
    assert out[1:4] == ["[0, 2]", "2", "True"]
    assert "'feasible': True" in out[4]


def test_five_cycle_rejects_a_hand_written_broken_set(canned, capsys):
    canned.solution = [1, 1, 0, 0, 0]                     # vertices 0 and 1 share an edge
    out = run("five_cycle.py", capsys)
    assert out[1:4] == ["[0, 1]", "2", "False"]
    assert "'feasible': False" in out[4]


def test_five_cycle_no_answer_raises(canned, capsys):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution"):
        run("five_cycle.py", capsys)


# ---- qoblib_graphs.py ------------------------------------------------------------------------------

GEN = "c a tiny hand-written graph under the file name the script reads\np edge 4 3\ne 1 2\ne 2 3\ne 3 4\n"
BROCK = "c a triangle\np edge 3 3\ne 1 2\ne 1 3\ne 2 3\n"


@pytest.fixture
def graphs(tmp_path, monkeypatch):
    (tmp_path / "gen200_p0-9_44.gph").write_text(GEN)
    (tmp_path / "brock400-1.gph").write_text(BROCK)
    monkeypatch.chdir(tmp_path)


def test_qoblib_reads_graphs_and_checks_hand_written_sets(canned, graphs, capsys):
    answers = {4: [1, 0, 1, 0], 3: [0, 0, 1]}            # path: {0, 2}; triangle: {2}
    canned.solution = lambda call: answers[call["n"]]
    out = run("qoblib_graphs.py", capsys)
    assert [c["n"] for c in canned.calls] == [4, 3]
    assert all(c["m"] == 0 and c["time_limit_s"] == 1 for c in canned.calls)   # penalty form: no rows
    assert out == ["gen200_p0-9_44 4 3", "0", "2", "brock400-1 3 3", "0", "1"]


def test_qoblib_counts_edges_inside_a_broken_set(canned, graphs, capsys):
    canned.solution = lambda call: [1] * call["n"]        # every vertex chosen: every edge inside
    out = run("qoblib_graphs.py", capsys)
    assert out == ["gen200_p0-9_44 4 3", "3", "4", "brock400-1 3 3", "3", "3"]


def test_qoblib_no_answer_raises(canned, graphs, capsys):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution for gen200_p0-9_44"):
        run("qoblib_graphs.py", capsys)


# ---- kings_lattice.py ------------------------------------------------------------------------------

def test_kings_lattice_corner_set_meets_the_block_bound(canned, capsys):
    canned.solution = [1, 0, 1, 0, 0, 0, 1, 0, 1]         # the four corners, by hand
    out = run("kings_lattice.py", capsys)
    assert canned.calls[0]["n"] == 9 and canned.calls[0]["m"] == 0
    assert out == ["20", "True", "4", "4", "True"]


def test_kings_lattice_rejects_a_hand_written_broken_set(canned, capsys):
    canned.solution = [1, 1, 0, 0, 0, 0, 0, 0, 0]         # two neighbors
    out = run("kings_lattice.py", capsys)
    assert out == ["20", "False", "2", "4", "False"]


def test_kings_lattice_smaller_set_is_below_the_bound(canned, capsys):
    canned.solution = [0, 0, 0, 0, 1, 0, 0, 0, 0]         # the center only: valid, not proved optimal
    out = run("kings_lattice.py", capsys)
    assert out == ["20", "True", "1", "4", "False"]


def test_kings_lattice_no_answer_raises(canned, capsys):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution"):
        run("kings_lattice.py", capsys)


def test_fetch_graphs_writes_both_files_and_skips_existing(tmp_path, capsys):
    import io
    import runpy

    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "fetch_graphs.py"), run_name="fetch")
    asked = []

    def opener(url, timeout=None):                     # a fixed, hand-written file body; no network
        asked.append(url)
        return io.BytesIO(b"p edge 2 1\ne 1 2\n")

    (tmp_path / "brock400-1.gph").write_text("already\n")
    ns["fetch"](tmp_path, opener=opener)
    assert asked == [ns["BASE"] + "gen200_p0-9_44.gph"]
    assert (tmp_path / "gen200_p0-9_44.gph").read_bytes() == b"p edge 2 1\ne 1 2\n"
    assert (tmp_path / "brock400-1.gph").read_text() == "already\n"
