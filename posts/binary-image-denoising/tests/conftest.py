"""Test setup: this folder's scripts on sys.path, no API key in the environment, and a `canned` fixture that
returns FIXED, hand-written answers in place of the service (nothing is solved; see tests/canned.py)."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]
os.environ.pop("FOURCOLORS_API_KEY", None)          # a test must never reach the API
os.environ.pop("FOURCOLORS_KEY_FILE", None)


@pytest.fixture
def canned(monkeypatch):
    """fourcolors.qubo.solve/submit return the FIXED assignment a test sets on `canned.solution`."""
    import canned as _canned

    monkeypatch.delenv("FOURCOLORS_API_KEY", raising=False)
    monkeypatch.delenv("FOURCOLORS_KEY_FILE", raising=False)
    return _canned.CannedQubo().install(monkeypatch)
