"""The post's three snippets end to end. The QUBO call gets a FIXED, hand-written answer (tests/canned.py): the
clean image, or a broken one. Nothing is solved or searched; the two plain-Python checks call nothing at all."""
import runpy
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script, capsys, monkeypatch):
    monkeypatch.chdir(HERE)
    runpy.run_path(str(HERE / script), run_name="__main__")
    return capsys.readouterr().out.split("\n")[:-1]


def images():
    """The clean and noisy 64 x 64 images of step three, drawn exactly as the script draws them."""
    h, w = 64, 64
    rng = np.random.default_rng(1)
    clean = np.zeros((h, w), dtype=int)
    clean[8:56, 8:56] = 1
    clean[16:48, 24:56] = np.arange(24, 56) % 2
    noisy = clean ^ (rng.random((h, w)) < 0.10)
    return clean, noisy


def energy(x, noisy, lam=22, beta=13, gamma=26):
    """E(x) of step three, written directly from the formula (pixel costs plus pair costs)."""
    e = lam * int((x != noisy).sum()) + beta * int((x[1:] != x[:-1]).sum())
    wh = np.full((64, 63), beta)
    wh[16:48, 24:55] = beta - gamma
    return e + int((wh * (x[:, 1:] != x[:, :-1])).sum())


@pytest.fixture
def no_service(monkeypatch):
    import fourcolors.qubo

    def no_call(*a, **k):
        raise AssertionError("this check must not call the service")

    monkeypatch.setattr(fourcolors.qubo, "solve", no_call)


def test_relabel_check(no_service, capsys, monkeypatch):
    out = run("relabel_check.py", capsys, monkeypatch)
    assert out == ["523264", "(34176, 356)", "(564, 356)"]          # the post's table


def test_denoise_with_the_clean_image(canned, capsys, monkeypatch):
    clean, noisy = images()
    canned.solution = clean.ravel().tolist()                         # hand-written answer: the clean image
    out = run("denoise_stripes.py", capsys, monkeypatch)
    assert out[0] == "992"                                           # 32 rows x 31 striped pairs
    assert int(out[1]) == energy(clean, noisy)                       # objective is E(x) itself (offset included)
    assert float(out[2]) == pytest.approx(np.mean(noisy != clean))
    assert float(out[3]) == 0.0
    call = canned.calls[0]
    assert call["n"] == 64 * 64 and call["time_limit_s"] == 1 and call["seed"] == 1


def test_denoise_with_a_broken_image(canned, capsys, monkeypatch):
    clean, noisy = images()
    canned.solution = (1 - clean).ravel().tolist()                   # every pixel wrong
    out = run("denoise_stripes.py", capsys, monkeypatch)
    assert int(out[1]) == energy(1 - clean, noisy)
    assert float(out[3]) == 1.0


def test_denoise_no_answer(canned, capsys, monkeypatch):
    canned.solution = lambda call: None
    with pytest.raises(RuntimeError, match="No solution returned"):
        run("denoise_stripes.py", capsys, monkeypatch)


def test_graph_cut_check(no_service, capsys, monkeypatch):
    out = run("graph_cut_check.py", capsys, monkeypatch)
    assert out[1] == "True"                                          # the cut value is the decoded image's energy
    clean, noisy = images()
    assert int(out[0]) <= energy(clean, noisy, gamma=0)              # no image beats the exact minimum
    assert 0.10 < float(out[2]) < 0.13     # the smooth model erases the stripes: 512 of 4,096 pixels sit in them
