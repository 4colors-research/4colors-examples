# Fetch the two QOBLIB graphs that qoblib_graphs.py reads, into this folder.
# Source: https://github.com/ZIB-AOPT/QOBLIB (independent set class; data under CC BY 4.0).
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ZIB-AOPT/QOBLIB/main/07-independentset/instances/"
NAMES = ["gen200_p0-9_44.gph", "brock400-1.gph"]


def fetch(folder=Path(__file__).resolve().parent, opener=urllib.request.urlopen):
    for name in NAMES:
        path = folder / name
        if path.exists():
            print(f"{name}: already here")
            continue
        with opener(BASE + name, timeout=60) as response:
            path.write_bytes(response.read())
        print(f"{name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
