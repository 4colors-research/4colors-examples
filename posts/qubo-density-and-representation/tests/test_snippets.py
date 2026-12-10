"""The post's four snippets end to end, with the service replaced by FIXED, hand-written answers (tests/canned.py).
Nothing is solved or searched: each test chooses the answer the script receives and checks what the script prints."""
import runpy
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def canned(monkeypatch):
    import canned as _canned

    monkeypatch.delenv("FOURCOLORS_API_KEY", raising=False)
    monkeypatch.delenv("FOURCOLORS_KEY_FILE", raising=False)
    return _canned.CannedQubo().install(monkeypatch)


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def test_ring_degree(canned, capsys, monkeypatch):
    canned.solution = [1, 0, 0, 1] * 25                     # a hand-written assignment of the 100 variables
    out = run("ring_degree.py", capsys, monkeypatch)
    assert out[0] == "800"                                  # n * degree / 2 couplings
    assert out[1] == "finished"
    assert out[3] == "50"                                   # variables set to 1
    assert float(out[2]) == float(out[4])                   # the recomputed energy equals the reported one
    assert canned.calls[0]["n"] == 100 and canned.calls[0]["time_limit_s"] == 1


def test_ring_degree_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution returned"):
        run("ring_degree.py", capsys, monkeypatch)


def mimo_sent():
    """The symbols the script transmits (its own seed and draws, repeated here), used as the hand-written answer."""
    rng = np.random.default_rng(1)
    rng.normal(size=(16, 16))
    return [int(s) for s in rng.choice([-1, 1], size=16)]


def test_mimo_detection_accepts_the_sent_symbols(canned, capsys, monkeypatch):
    canned.solution = mimo_sent()
    out = run("mimo_detection.py", capsys, monkeypatch)
    assert out == ["120", "0", "True"]                      # fully dense; no bit errors; fits y as well as sent
    assert canned.calls[0]["n"] == 16 and canned.calls[0]["seed"] == 1


def test_mimo_detection_counts_bit_errors(canned, capsys, monkeypatch):
    sent = mimo_sent()
    canned.solution = [-s for s in sent]                    # every symbol wrong
    out = run("mimo_detection.py", capsys, monkeypatch)
    assert out == ["120", "16", "False"]


# tasks 0..3 -> slots 1, 2, 0, 0: cost 1 + 1 + 3 + 1, plus 2 for tasks 2 and 3 sharing slot 0
VALID = [0, 1, 0,  0, 0, 1,  1, 0, 0,  1, 0, 0]


def test_penalty_vs_exact_rows(canned, capsys, monkeypatch):
    canned.solution = VALID
    out = run("penalty_vs_exact_rows.py", capsys, monkeypatch)
    assert out == ["penalty 30", "penalty 8", "True", "8",          # 18 slot-sharing + 12 penalty couplings
                   "exact rows 18", "exact rows 8", "True", "8"]
    assert [c["m"] for c in canned.calls] == [0, 4]                 # rows only in the exact model


def test_penalty_vs_exact_rows_flags_a_broken_answer(canned, capsys, monkeypatch):
    canned.solution = [0] * 12                                      # no task placed
    out = run("penalty_vs_exact_rows.py", capsys, monkeypatch)
    assert out[1] == "penalty 80" and out[2] == "False"             # the offset P * tasks, and the rows fail


def test_rounding_check_calls_nothing(capsys, monkeypatch):
    import fourcolors.qubo

    def no_call(*a, **k):
        raise AssertionError("the rounding check must not call the service")

    monkeypatch.setattr(fourcolors.qubo, "solve", no_call)
    out = run("rounding_check.py", capsys, monkeypatch)
    assert out == ["[(1, 0)]", "[(1, 0)]", "[(1, 0), (1, 1)]"]
