# Establish a classical reference before spending QPU time

**Read the post:** [Establish a classical reference before spending QPU time](https://4colors-research.com/explore/selecting-quantum-optimization-experiments/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=readme-top), [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=readme-top)

Before paying for QPU time, test whether classical methods already solve the same graph. A proved optimum can tell
you which benchmark to replace. The scripts here solve maximum independent set on a five-vertex cycle, on two
published benchmark graphs and on a small King's lattice, and check every returned set against the edge list.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Solve and check a small graph

Builds the five-cycle with one exact row per edge, asks the service for the largest independent set in a 1 s job,
and checks the chosen vertices against the edge list beside the service's own row check.

```bash
python five_cycle.py
```

Expected output:

```text
finished
[1, 3]
2
True
{'m': 5, 'feasible': True, 'rows_checked': 5, 'rows_violated': 0}
```

### 2. Compare with the published showcase

Reads the QOBLIB graphs gen200_p0-9_44 and brock400-1, solves each as a penalty model in a 1 s job, counts the
edges inside the returned set and prints its size. The script reads the two graph files from the current folder;
`fetch_graphs.py` downloads them from the [QOBLIB repository](https://github.com/ZIB-AOPT/QOBLIB) (independent set
class, data under CC BY 4.0).

```bash
python fetch_graphs.py      # downloads gen200_p0-9_44.gph and brock400-1.gph from QOBLIB into this folder
python qoblib_graphs.py
```

Expected output:

```text
gen200_p0-9_44 200 1990
0
44
brock400-1 400 20077
0
25
```

### 3. Bound the optimum when no proof is in reach

Solves a full three-by-three King's lattice in penalty form in a 1 s job, checks the set against every conflict
pair, and computes the two-by-two block bound from the site coordinates alone.

```bash
python kings_lattice.py
```

Expected output:

```text
20
True
4
4
True
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs each script end to end and checks the model it builds (variables, rows), that its
check accepts a valid independent set and rejects one with an edge inside, the block bound, and the no-answer
branch. The tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they are a two-call pre-flight check
(optimizer, then compiler) for Max-Cut instances, and they use the compiler as well as the optimizer.

### Setup

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime networkx matplotlib pyyaml pytest
```

The scripts import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory.

### Step 1: call 1, the optimizer

```python
import fourcolors.qubo
import examplekit, triage

inst = next(i for i in triage.instances() if i["id"] == "reg3_n96")
m = triage.qubo_model(inst["n"], inst["edges"], inst["weights"])    # Max-Cut, E(x) = -cut(x)
r = fourcolors.qubo.solve(m, time_limit_s=10, seed=1)
f = examplekit.result_fields(r)
sig = triage.classical_signal(f["trajectory"], f["solver_objective"], budget_s=10)
print(triage.cut(inst["edges"], inst["weights"], r.solution), sig["t_final_s"])
```

### Step 2: call 2, the compiler

```python
import circuitkit as ck
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

qc = triage.qaoa_circuit(inst["n"], inst["edges"], inst["weights"], p=1)
fez = targets.from_qiskit(FakeFez())      # the device's description and its published calibration
res = fourcolors.quantum.compiler.compile(qc, target=fez, time_budget_s=10, seed=1,
                                          approximation_mode="exact", verify="skip")
esp = ck.estimated_esp(res.to_qiskit(), FakeFez().target)    # a model from the published calibration
print(ck.circuit_metrics(res.to_qiskit())["two_qubit_gates"], esp)
```

The circuit is QAOA at p = 1 with fixed angles; the check compiles it, it does not run it or optimize angles. A
deeper p multiplies the two-qubit gates and divides the ESP accordingly.

### Step 3: the verdict, and the whole set

```python
print(triage.verdict(sig["t_final_s"], esp))     # one of the four boxes
```

```bash
python check.py --out runs/triage                # 30 instances: 30 solves x 10 s + 30 compiles x 10 s
python plot.py runs/triage --figs figs
```

`check.py` also runs Qiskit O3 on the same circuit for the same seconds (seeds until the budget is spent, best
kept, the published calibration as-is), so you can see how much of the ESP is the compiler's doing.

### Unit tests for these scripts

`tests/test_triage.py` checks that the 30 instances are seeded, unique and fit one device, that the family shapes
are right, that the QUBO energy is minus the cut on every assignment, that the QAOA circuit has one rzz per edge per
layer, the trajectory signal on hand-made trajectories, the four boxes and the line crossing, that the selection
draws Qiskit only where 4colors is strictly higher, and the plumbing of `check.py` and `plot.py` with canned answers.
