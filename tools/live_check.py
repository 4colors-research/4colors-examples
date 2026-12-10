#!/usr/bin/env python3
"""Run a product's examples live against the 4colors service, one after another, and record what happened.

    python tools/live_check.py --products qubo --out /tmp/live-qubo            # QUBO quickstart + tutorials
    python tools/live_check.py --products qubo,compiler,platform --out DIR
    python tools/live_check.py --products compiler --dry-run                   # list what would run
    python tools/live_check.py --products qubo,compiler --posts --only posts/qubo-puzzles --out DIR

This is the release step "run every example of that product live" (RELEASING.md). It needs a key, read the same
way the examples read it: FOURCOLORS_KEY_FILE (a file holding the key) or FOURCOLORS_API_KEY. The key is never
printed or written. Every job bills its run time: --dry-run lists each example's command and its "billed_s_max"
(the most execution time it can bill, from example.json) before anything runs.

Each example's "run" field in example.json is the command, run in the example's folder. Output per example goes to
DIR/<slug>.out and DIR/<slug>.err, and one JSON line per example to DIR/results.jsonl (slug, path, products,
command, exit code, wall seconds, start time, client version). Exit 0 only if every example exited 0.
Blog-post folders are skipped unless --posts is given; then a post whose example.json has "run" is included. A
post's "run" may be a list of commands (one per script): each runs in turn, its output goes to
DIR/<slug>--<script>.out and .err, and each gets its own line in results.jsonl. --only limits the run to the
example folders named (repeatable).
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import products as P  # noqa: E402

KINDS = ("quickstart", "tutorial")


def selected(slugs: List[str], repo: Path = P.REPO, posts: bool = False, only: Optional[List[str]] = None) -> List[dict]:
    kinds = KINDS + (("post",) if posts else ())
    want = {o.strip("/") for o in only or []}
    out = [m for m in P.examples(repo)
           if m.get("kind") in kinds and m.get("run") and set(P.products_of(m)) & set(slugs)
           and (not want or m["path"] in want)]
    order = {"quickstart": 0, "tutorial": 1, "post": 2}
    return sorted(out, key=lambda m: (order[m["kind"]], m["path"]))


def commands(m: dict) -> List[str]:
    """The example's commands: "run" is one command, or (for a post) a list of them."""
    return list(m["run"]) if isinstance(m["run"], list) else [m["run"]]


def out_name(m: dict, cmd: str) -> str:
    if not isinstance(m["run"], list):
        return m["slug"]
    return f"{m['slug']}--{Path(shlex.split(cmd)[1]).stem}"


def key_env() -> Optional[dict]:
    """The environment for the examples, with the key in FOURCOLORS_API_KEY, or None when there is no key."""
    env = dict(os.environ)
    path = env.get("FOURCOLORS_KEY_FILE")
    if path:
        env["FOURCOLORS_API_KEY"] = Path(path).expanduser().read_text().strip()
        env.pop("FOURCOLORS_KEY_FILE")
    return env if env.get("FOURCOLORS_API_KEY") else None


def client_version(python: str) -> Optional[str]:
    r = subprocess.run([python, "-c", "import fourcolors; print(fourcolors.__version__)"],
                       capture_output=True, text=True)
    return r.stdout.strip() or None


def run_one(cmd, cwd, env, so, se, limit: float):
    """Run one example; at `limit` seconds send Ctrl-C (SIGINT), which stops its job on the service and keeps the
    best so far, then kill it if it has not ended 30 s later. Returns the exit code, or "timeout"."""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=so, stderr=se)
    try:
        return proc.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return "timeout"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--products", required=True, help="comma-separated product slugs, e.g. qubo or qubo,compiler")
    p.add_argument("--out", help="directory for the outputs and results.jsonl (required unless --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="list the examples and their billed-time ceilings")
    p.add_argument("--timeout", type=float, default=1200, help="seconds per example (default %(default)s)")
    p.add_argument("--deadline", help="UTC time the whole check must end by (e.g. 2026-11-24T14:50:00Z): an example "
                                      "that cannot finish by then (billed_s_max + 60 s) is skipped, and a running "
                                      "one is stopped with Ctrl-C at the deadline (the job stops, its best is kept)")
    p.add_argument("--posts", action="store_true", help="include blog-post folders whose example.json has \"run\"")
    p.add_argument("--only", action="append", default=[], help="run only this example folder (repeatable)")
    p.add_argument("--repo", default=str(P.REPO))
    a = p.parse_args(argv)
    deadline = calendar.timegm(time.strptime(a.deadline, "%Y-%m-%dT%H:%M:%SZ")) if a.deadline else None
    repo = Path(a.repo)
    slugs = [s.strip() for s in a.products.split(",") if s.strip()]
    unknown = sorted(set(slugs) - set(P.by_slug(repo)))
    if unknown:
        print(f"live_check: unknown product(s) {unknown}; see products.json", file=sys.stderr)
        return 2
    todo = selected(slugs, repo, posts=a.posts, only=a.only)
    total = sum(m.get("billed_s_max") or 0 for m in todo)
    for m in todo:
        print(f"{m['path']}: {' ; '.join(commands(m))}  (bills at most {m.get('billed_s_max', '?')} s)")
    print(f"live_check: {len(todo)} example(s); at most {total:g} s of billed execution time in all")
    if a.dry_run:
        return 0
    if not a.out:
        print("live_check: --out is required", file=sys.stderr)
        return 2
    env = key_env()
    if env is None:
        print("live_check: no key (FOURCOLORS_KEY_FILE or FOURCOLORS_API_KEY)", file=sys.stderr)
        return 2
    env["PYTHONUNBUFFERED"] = "1"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    version = client_version(sys.executable)
    failed = []
    with (out / "results.jsonl").open("a") as rows:
        for m in todo:
            if deadline is not None and deadline - time.time() < (m.get("billed_s_max") or 0) + 60:
                started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                rows.write(json.dumps({"slug": m["slug"], "path": m["path"], "exit": "skipped-deadline",
                                       "started_utc": started}) + "\n")
                print(f"SKIP {m['path']} (would not finish by the deadline)", flush=True)
                failed.append(m["path"])
                continue
            ok = True
            for k, run in enumerate(commands(m)):
                cmd = [sys.executable if c == "python" else c for c in shlex.split(run)]
                started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                t0 = time.monotonic()
                limit = a.timeout if deadline is None else min(a.timeout, max(deadline - time.time(), 1))
                name = out_name(m, run)
                with (out / f"{name}.out").open("w") as so, (out / f"{name}.err").open("w") as se:
                    rc = run_one(cmd, repo / m["path"], env, so, se, limit)
                wall = round(time.monotonic() - t0, 2)
                row = {"slug": m["slug"], "path": m["path"], "products": P.products_of(m), "command": run,
                       "exit": rc, "wall_s": wall, "started_utc": started, "client_version": version}
                if isinstance(m["run"], list):
                    row["step"] = k
                rows.write(json.dumps(row) + "\n")
                rows.flush()
                print(f"{'ok  ' if rc == 0 else 'FAIL'} {m['path']} {run if isinstance(m['run'], list) else ''}"
                      f"({wall} s, exit {rc})", flush=True)
                ok = ok and rc == 0
            if not ok:
                failed.append(m["path"])
    print(f"live_check: {len(todo) - len(failed)} of {len(todo)} passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
