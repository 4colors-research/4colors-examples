"""Test setup: this folder and tests/ on sys.path, no API key in the environment, and a `canned` fixture that
makes fourcolors.quantum.compiler.compile/submit return the input circuit unchanged (tests/canned.py). Nothing
is compiled and nothing is sent."""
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
    import canned as _canned

    monkeypatch.delenv("FOURCOLORS_API_KEY", raising=False)
    monkeypatch.delenv("FOURCOLORS_KEY_FILE", raising=False)
    return _canned.CannedCompiler().install(monkeypatch)
