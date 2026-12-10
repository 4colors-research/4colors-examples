"""The post's snippets end to end, with the service replaced by FIXED, hand-written spin assignments
(tests/canned.py, or a small hand-written result below). Nothing is solved or searched."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def all_up_or_down(call):
    """Hand-written answers: all spins up for odd seeds, all down for even ones (the same energy, by symmetry)."""
    return [1 if call["seed"] % 2 else -1] * call["n"]


def test_repeated_jobs_and_trajectory(canned, capsys, monkeypatch):
    canned.solution = all_up_or_down
    out = run("repeated_jobs.py", capsys, monkeypatch)
    assert len(out) == 5 + 1 + 1 + 2                      # five seeds, the best, one trajectory step, two checks
    energies = []
    for seed, line in zip((1, 2, 3, 4, 5), out[:5]):
        s, energy, agrees = line.split()
        assert int(s) == seed and agrees == "True"      # the script's own rescoring matches the reported energy
        energies.append(int(energy))
    assert len(set(energies)) == 1 and int(out[5]) == min(energies)
    t, per_spin = out[6].split()
    assert float(per_spin) == pytest.approx(energies[0] / 8000)
    assert out[7] == "True" and out[8] == "3.0"           # last step is the answer; billed at the 3 s limit
    assert [c["n"] for c in canned.calls] == [8000] * 6
    assert [c["time_limit_s"] for c in canned.calls] == [1] * 5 + [3]
    assert [c["seed"] for c in canned.calls] == [1, 2, 3, 4, 5, 1]


def test_repeated_jobs_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution returned"):
        run("repeated_jobs.py", capsys, monkeypatch)


def test_million_spins(capsys, monkeypatch):
    """upload() returns a fixed id; solve(input_id=...) returns all spins up, with the energy of that state
    (the sum of the uploaded couplings) as the reported objective for seed 1 and a wrong one for seeds 2 and 3."""
    import fourcolors.qubo

    uploaded, solved = [], []

    def upload(model, *, vartype=None, **kw):
        uploaded.append((len(model), vartype, sum(model.values())))
        return "ab" * 32

    def solve(model=None, time_limit_s=10, *, input_id=None, seed=None, **kw):
        solved.append((input_id, time_limit_s, seed))
        n_couplings, _, total = uploaded[0]
        objective = total if seed == 1 else total + 2
        return SimpleNamespace(solution=[1] * 1_000_000, objective=objective, status="finished")

    monkeypatch.setattr(fourcolors.qubo, "upload", upload)
    monkeypatch.setattr(fourcolors.qubo, "solve", solve)
    out = run("million_spins.py", capsys, monkeypatch)
    assert uploaded[0][:2] == (3_000_000, "SPIN")
    assert solved == [("ab" * 32, 10, 1), ("ab" * 32, 10, 2), ("ab" * 32, 10, 3)]
    assert out[0] == "ab" * 32
    per_spin = uploaded[0][2] / 1_000_000
    assert out[1] == f"1 {per_spin} True"
    assert out[2] == f"2 {per_spin} False" and out[3] == f"3 {per_spin} False"   # a wrong report is caught
