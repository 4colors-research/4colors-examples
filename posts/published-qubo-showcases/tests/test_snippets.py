"""The post's snippet (run.py) runs end to end on FIXED, hand-written answers from the `canned` fixture and on
small hand-written .kp files in a temporary folder (not the published instances). Nothing calls the service and
nothing searches: each test picks the 0/1 answer itself."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NAMES = ["s200_2", "s200_3", "s500_1", "s500_2", "s500_3", "s1000_1", "s1000_2", "s1000_3", "s2000_1", "s2000_2"]
SMALL = "3 10\n6 5\n5 4\n4 6\n"                       # 3 items, capacity 10; (value, weight) = (6,5) (5,4) (4,6)
LARGE = "2000 2000.0\n" + "1 1\n" * 2000              # 2,000 items of value 1 and weight 1, capacity 2,000


def write_files(folder):
    for name in NAMES:
        (folder / f"{name}.kp").write_text(LARGE if name.startswith("s2000") else SMALL)


def run_script(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, out.getvalue().strip().splitlines()


def test_ten_files_on_hand_written_answers(canned, tmp_path, monkeypatch):
    write_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    canned.solution = lambda call: [1, 1, 0] if call["n"] == 3 else [1] * 2000   # by hand
    g, lines = run_script("run.py")
    # one job per file: one variable per item, one capacity row, 1 s (4 s at 2,000 items)
    assert [c["n"] for c in canned.calls] == [3] * 8 + [2000] * 2
    assert all(c["m"] == 1 for c in canned.calls)
    assert [c["time_limit_s"] for c in canned.calls] == [1] * 8 + [4] * 2
    assert sum(c["time_limit_s"] for c in canned.calls) == 16
    assert len(lines) == 40
    assert lines[0:4] == ["s200_2 finished", "11 65253", "True", str(round(100 * (65253 - 11) / 65253, 2))]
    assert lines[32:36] == ["s2000_1 finished", "2000 638952", "True", str(round(100 * (638952 - 2000) / 638952, 2))]
    model = g["model"]                                # the last model built: the capacity as one row
    assert model.n == 2000 and model.m == 1 and model.feasible([1] * 2000)


def test_overweight_answer_fails_the_check(canned, tmp_path, monkeypatch):
    write_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    canned.solution = lambda call: [1, 1, 1] if call["n"] == 3 else [1] * 2000   # by hand: weight 15 > 10
    _, lines = run_script("run.py")
    assert lines[1] == "15 65253" and lines[2] == "False"


def test_no_answer_prints_status_and_reason(canned, tmp_path, monkeypatch):
    write_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    canned.solution = lambda call: None               # the service found nothing
    _, lines = run_script("run.py")
    assert lines == [f"{name} finished {{'code': 'no_feasible_found'}}" for name in NAMES]
