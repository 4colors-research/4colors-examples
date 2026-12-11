# How much does routing cost in shared-target quantum circuits?

**Read the post:** [How much does routing cost in shared-target quantum circuits?](https://4colors-research.com/insights/star-shaped-quantum-circuits/?utm_source=github&utm_medium=examples&utm_campaign=star-shaped-quantum-circuits&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=star-shaped-quantum-circuits&utm_content=readme-top)

A Bernstein-Vazirani oracle is a star: every control acts on one shared target, which a sparse device such as heavy-hex cannot hold without moving states, and the post measures how many two-qubit gates that routing takes. The code here compiles a 100-qubit oracle with a random secret, checks the returned circuit for legality on the working couplers, logical correspondence and a gate recount, and builds a Qiskit level 3 reference on the same couplers.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=star-shaped-quantum-circuits&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" qiskit-aer
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile the oracle, check the route and build the Qiskit reference

Step two continues from step one, so both post blocks are in one script, in post order. It compiles the oracle for a bundled heavy-hex design with a 10 s budget, prints the two-qubit gates per input CNOT and where the target ended, then runs the three checks and one Qiskit level 3 run on the same working couplers.

```bash
python bv_oracle_route.py
```

Expected output:

```text
48
79
1.6458333333333333
7
pending
True
True
True
237
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end on a hand-written star target and checks the compile it requests, the printed counts, that the three checks pass on a valid answer and fail on a failed coupler or a wrong final layout, and the no-circuit branch. The tests feed fixed, hand-written answers (the input circuit back, unchanged, with a fixed layout) and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile oracles of 50 to 150 qubits for FakeFez at several budgets and seeds, check each answer, and draw the comparison.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime qiskit-aer networkx matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

`run.py` and `plot.py` import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory.

#### Step 1: build the circuit and look at it

```python
import circuitkit as ck

secret = ck.random_secret(150, seed=150)   # the post's secret: random, fixed by n (about 75 ones)
qc = ck.bernstein_vazirani(secret)         # 151 qubits; one CNOT into qubit 150 per 1 bit
print(len(ck.interaction_edges(qc)))
```

The main pass uses a random secret, the usual BV benchmark. `--secret ones` runs the all-ones secret, the full star
and the worst case for routing; it is an optional second pass at the same cost.

#### Step 2: compile it for the chip, with a time budget

```python
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())     # the device's description and its published calibration
res = fourcolors.quantum.compiler.compile(qc, target=fez, time_budget_s=10, seed=1,
                                          approximation_mode="exact", verify="skip")
out = res.to_qiskit()
print(ck.circuit_metrics(out))           # two_qubit_gates, two_qubit_depth, depth, gates_on_failed_couplers
print(res.engine["version"], res.billed_s, res.job.id)
```

A target is a description of the device (couplers, native gates, calibration), never a name. `time_budget_s` is
the one knob: the service returns the best circuit it found by then. The calibration marks the device's failed
couplers (error 1.0), so the compile avoids them.

The Qiskit arm is `transpile(qc, target=FakeFez().target, optimization_level=3, seed_transpiler=s)`, repeated with
new seeds until the same number of seconds is spent, keeping the best. That is generous to Qiskit: it gets
best-of-seeds, not one try.

#### Step 3: check the answer

```python
import bv_check, blocks

print(bv_check.returns_secret(out, secret))   # {"ok": True, "method": "clifford_tableau" or "mps_64_shots", ...}
print(blocks.block_counts(out)["blocks"])     # {"cx": ..., "cx_move": ..., "swap": ..., ...}
```

`returns_secret` runs the compiled circuit from |0...0>, reads each measured qubit through the circuit's own measure
instructions (so routing and the final layout are covered), and checks that the bits are certain and spell the
secret. It uses an exact Clifford tableau when every single-qubit run is a Clifford. Some compilers (Qiskit at
level 3) re-synthesize two-qubit blocks into pieces that are Clifford only as a whole; those outputs go through
Aer's matrix-product-state simulator instead (no truncation, 64 shots; BV's ideal state is a product state, so this
stays cheap at 151 qubits). Each row records which method ran.

#### Step 4: run the whole comparison and draw it

```bash
python run.py --out results/bv                  # n = 50..150, budgets 10 and 60 s, seeds 1..5, random secret
python plot.py results/bv --figs figs
```

`plot.py` prints the table of medians over seeds, writes the figures, and writes `figs/selection.md`: which cells
the charts show, the line that goes under each chart, and the block table.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that BV returns its secret on a simulator, that the interaction graph is a star, that the gate
counter agrees with Qiskit's counts, that the 4colors target is the device with its published calibration, that the
Clifford check passes correct outputs (both methods) and fails a wrong secret or a non-Clifford circuit, that the
block classes are right on a CNOT, a SWAP and a CNOT-then-SWAP, that the selection rule shows only strict wins, and
check the plumbing of `run.py` and `plot.py` on fixed circuits.
