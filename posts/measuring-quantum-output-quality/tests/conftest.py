"""Test setup: this folder and tests/ on sys.path, no key in the environment, and a `canned` fixture that answers
every compile with a FIXED canned result (tests/canned.py: the input circuit sent back unchanged). Nothing is
compiled and nothing reaches the network."""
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
    """fourcolors.quantum.compiler.compile/submit return the input circuit unchanged as a canned result."""
    import canned as _canned

    monkeypatch.delenv("FOURCOLORS_API_KEY", raising=False)
    monkeypatch.delenv("FOURCOLORS_KEY_FILE", raising=False)
    return _canned.CannedCompiler().install(monkeypatch)
