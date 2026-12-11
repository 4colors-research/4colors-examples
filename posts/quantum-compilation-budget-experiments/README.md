# How much compilation time does a quantum circuit need?

**Read the post:** [How much compilation time does a quantum circuit need?](https://4colors-research.com/explore/quantum-compilation-budget-experiments/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compilation-budget-experiments&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compilation-budget-experiments&utm_content=readme-top)

On IBM's Grover tutorial circuit, the 4colors Quantum Compiler reaches a lower two-qubit depth in a 1 s budget than Qiskit level 3's best of ten runs, and more budget lowers it further. The script here builds the tutorial's nine-qubit Grover circuit, compiles it with Qiskit level 3 ten times for a reference, runs a ladder of 4colors compiles at 1 s, 1.8 s and 10 s, checks each answer against the device's working couplers, and then watches one 10 s job improve and stops it once a depth target is met.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compilation-budget-experiments&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" "qiskit-ibm-runtime==0.51.0"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Build the circuit, run the budget ladder and watch one job improve

The post's three code blocks are fragments of one program (each continues from the one before), so they are kept
together in one script, verbatim and in post order, each marked `# --- post block <k> ---`. Step one builds the
Grover circuit and the Qiskit level 3 best of ten on FakeFez, IBM Fez's published description and calibration.
Step two sends 12 separate compile jobs (budgets 1 s, 1.8 s and 10 s, four seeds each) and recounts each answer's
two-qubit depth and checks every two-qubit gate against the working couplers. Step three submits one 10 s job, reads
each better circuit as it arrives, and stops the job once the depth is 40% below the Qiskit reference.

```bash
python grover_budget_ladder.py
```

Expected output:

```text
17
10128
14.656947232084349
1 1
9393
9393
True
pending
1 2
5234
5234
True
pending
1 3
5234
5234
True
pending
1 42
5234
5234
True
pending
1.8 1
5234
5234
True
pending
1.8 2
5234
5234
True
pending
1.8 3
5234
5234
True
pending
1.8 42
5234
... (25 more lines)
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The new tests (`tests/test_snippets.py`) run the script end to end with the compile calls patched to return a fixed,
hand-written circuit of a few CZ gates on IBM Fez couplers; they call nothing. They check the 12 ladder jobs' budgets
and seeds, the recount and coupler check (including a hand-written gate on a coupler the calibration marks as
failed), the stop in step three, and the exit when a job ends without a circuit.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compare longer compiles of twelve
circuits with a long-running Qiskit arm.

### The process, step by step

#### Setup

`run.py` and `plot.py` import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory.

#### Step 1: build the circuits

```python
import circuits

qc, info = circuits.build("qaoa_ba3_50_p3")     # QAOA Max-Cut, 3 layers, Barabasi-Albert graph, 50 qubits
print(info["qubits"], info["input_2q"])
```

`circuits.py` holds the twelve circuits, fixed before any run: QAOA Max-Cut on Barabasi-Albert graphs (27, 50 and
100 qubits) and on a 3-regular graph (50), a 2D transverse-field Ising Trotter circuit (36), a UCCSD-type
chemistry ansatz (16), a hardware-efficient ansatz with full entanglement (16), a ZZ feature map (20), an XY-mixer
portfolio QAOA (20), the QFT (32), Grover search (8) and amplitude estimation (9). `python circuits.py --out
circuits/` writes each one once as OpenQASM 3 and QPY with its sha256; both compilers read the same file.

#### Step 2: give the 4colors compiler a second, and watch the stream

```python
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())          # the device as Qiskit ships it, published calibration included
res = fourcolors.quantum.compiler.compile(qc, target=fez, time_budget_s=1, seed=1)
print(res.metrics["two_qubit_gates"], res.billed_s)

import time

t0 = time.monotonic()
job = fourcolors.quantum.compiler.submit(qc, target=fez, time_budget_s=60, seed=1)
points = []
for r in job.incumbents():                     # each better circuit as it is found, then the final one
    points.append((time.monotonic() - t0, r.metrics.get("two_qubit_gates")))
```

#### Step 3: decide whether longer pays

```python
import plateau

print(plateau.last_improvement_s(points))      # when the last better circuit arrived
print(plateau.time_to_within(points, 0.01))    # when it was first within 1 % of the final count
print(plateau.advice(points, budget_s=60))     # "plateau" or "longer may pay"
```

The rule of thumb in `plateau.advice` is simple: if the second half of the budget still bought more than 1 %, try
a longer budget; if it bought nothing, the answer you have is the answer. Run it once per circuit family you
care about, not once per circuit.

#### Step 4: give Qiskit the same time, properly

Qiskit's `optimization_level=3` is a fixed recipe. VF2Layout looks for a perfect placement; if there is none,
SabreLayout runs 20 layout trials with 4 forward-backward passes, then SabreSwap routes with its "decay"
heuristic, and an optimization loop runs until five rounds bring no gain. Reseeding repeats that recipe. The
post's Qiskit arm, **Qiskit-long** (`qiskit_long.py`), changes the recipe itself:

```bash
python qiskit_long.py --qasm circuits/qaoa_ba3_50_p3.qasm --id qaoa50 --budget 60 --workers 4 --out out/qaoa50
```

N worker processes, one per core, every thread pool at one thread, share these configurations. Each member doubles
its effort whenever the bigger run still fits in a third of the time left, and no trial starts that is not
predicted to finish before the deadline. The clock starts after every worker has imported Qiskit and warmed up.
When time is up, the best circuit wins, by the metric the chart shows. The driver is about 700 lines of plain
Qiskit, and you can use it on your own circuits.

#### Step 5: run the comparison and draw it

```bash
python run.py --out runs/qiskit-long   --arm qiskit-long   --workers 4 --cpus 4,5,6,7
python run.py --out runs/qiskit-reseed --arm qiskit-reseed --workers 4 --cpus 4,5,6,7
python run.py --out runs/4colors       --arm 4colors --qiskit runs/qiskit-long --stream
python plot.py runs/4colors runs/qiskit-long runs/qiskit-reseed --figs figs
```

The Qiskit arms run first: the 4colors arm reads, for each cell, how long Qiskit-long actually ran and how much it
approximated, and gets no more of either. `plot.py` writes the figures, the table and `figs/selection.md` (which
cells are shown, which are left out and why, and the line under each chart).

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that every circuit is gate-level, deterministic and the size the design says, that the UCCSD and
portfolio circuits keep their particle number and budget, that Grover amplifies its marked string and amplitude
estimation peaks at the right amplitude, that every Qiskit-long member keeps the operator and stays on the device's
couplers, that effort changes the passes, that the scheduler never starts a trial that cannot finish, that the
scorer and the driver agree on FakeFez, that the operator check is zero for an exact compile and sees a wrong one,
the plateau reader, the selection rule (tie band, best single member, over-budget, plan floor, verification,
strict wins), and the plumbing of `run.py` and `plot.py` on canned results.
