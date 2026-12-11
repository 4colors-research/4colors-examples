"""Repeat the QAOA and QFT rows of the topology tables with three seeds per entry (10 s each).

    python repeat_seeds.py --out results/repeat_seeds.jsonl [--seeds 1,2,3]

The post's tables came from one 10 s compile per entry; the compiler is a time-budgeted search, so a single compile
can land far from the typical result. This runs QAOA and QFT on all five graphs with each seed, prints one line per
compile and the median and range per entry, and writes every compile as a JSON line. 30 compiles, at most 300 s
billed.
"""
import argparse
import json
import statistics

from math import pi
import networkx as nx
from qiskit import QuantumCircuit
from fourcolors.quantum import compiler

n = 16
graphs = {
    "line": [[i, i + 1] for i in range(n - 1)],
    "ring": [[i, (i + 1) % n] for i in range(n)],
    "grid": [[i, i + 1] for i in range(n) if i % 4 < 3] + [[i, i + 4] for i in range(n - 4)],
    "tree": [[0, 1], [1, 2], [2, 3], [3, 4], [3, 5], [4, 6], [5, 7], [6, 8], [7, 9], [7, 10],
             [8, 11], [9, 12], [10, 13], [11, 14], [11, 15]],
    "cell": [[0, 1], [1, 2], [1, 7], [2, 3], [3, 4], [4, 5], [5, 6], [5, 8], [7, 10], [8, 14],
             [9, 10], [10, 11], [11, 12], [12, 13], [12, 15], [13, 14]],
}


def zz_layer(pairs, start_in_superposition):
    qc = QuantumCircuit(n)
    if start_in_superposition:
        qc.h(range(n))
    for a, b in pairs:
        qc.rzz(0.4, a, b)  # a ZZ interaction at a generic angle
    qc.rx(0.2, range(n))
    return qc


qft = QuantumCircuit(n)  # the 16-qubit QFT without its final swaps
for j in range(n):
    qft.h(j)
    for k in range(j + 1, n):
        qft.cp(pi / 2 ** (k - j), k, j)

circuits = {
    "Ising": zz_layer(graphs["grid"], False),  # its interactions are the grid's couplers
    "QAOA": zz_layer(nx.random_regular_graph(3, n, seed=16).edges, True),
    "QFT": qft,
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="results/repeat_seeds.jsonl")
    p.add_argument("--seeds", default="1,2,3")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    rows = []
    with open(a.out, "w") as f:
        for cname in ("QAOA", "QFT"):
            for gname, couplers in graphs.items():
                target = {"format_version": 2, "n_qubits": n, "two_qubit_gate": "cz", "couplers": couplers}
                for seed in seeds:
                    res = compiler.compile(circuits[cname], target, time_budget_s=10, seed=seed)
                    if res.circuit is None:  # stopped before a first answer
                        raise SystemExit(f"no circuit: {res.status}, {res.reason}")
                    row = {"circuit": cname, "graph": gname, "seed": seed,
                           "two_qubit_gates": res.metrics["two_qubit_gates"],
                           "two_qubit_depth": res.metrics["two_qubit_depth"], "billed_s": res.billed_s}
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(cname, gname, seed, row["two_qubit_gates"], row["two_qubit_depth"], flush=True)
    for cname in ("QAOA", "QFT"):
        for gname in graphs:
            for key in ("two_qubit_gates", "two_qubit_depth"):
                v = [r[key] for r in rows if r["circuit"] == cname and r["graph"] == gname]
                print(cname, gname, key, "median", statistics.median(v), "range", min(v), max(v))


if __name__ == "__main__":
    main()
