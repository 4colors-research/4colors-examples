"""Test setup: this folder and tests/ on sys.path, no key in the environment, and a `canned` fixture with a FIXED
canned result in place of the service (tests/canned.py). Nothing is solved."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]
os.environ.pop("FOURCOLORS_API_KEY", None)          # a test must never reach the service
os.environ.pop("FOURCOLORS_KEY_FILE", None)


@pytest.fixture
def canned(monkeypatch):
    """fourcolors.qubo.solve/submit return a FIXED canned result: all zeros, or the assignment a test sets on
    `canned.solution`. Nothing is solved."""
    import canned as _canned

    monkeypatch.delenv("FOURCOLORS_API_KEY", raising=False)
    monkeypatch.delenv("FOURCOLORS_KEY_FILE", raising=False)
    return _canned.CannedQubo().install(monkeypatch)
