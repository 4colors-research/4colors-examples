# Gate count, depth and the cost of a quantum circuit

**Read the post:** [Gate count, depth and the cost of a quantum circuit](https://4colors-research.com/insights/quantum-gate-count-and-depth/?utm_source=github&utm_medium=examples&utm_campaign=quantum-gate-count-and-depth&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-gate-count-and-depth&utm_content=readme-top)

Gate count measures work; depth measures sequential layers. Compile for the metric that limits your experiment and inspect the other one too. The script here compiles one 12-qubit `rzz` circuit twice for a bundled 156-qubit heavy-hexagon design, once per objective, recounts both results and reads their equivalence checks, then compiles it for a simulated 57-qubit device with and without its calibration and scores both by the error rates of the couplers they use.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-gate-count-and-depth&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile for each objective, compare the candidates, relate them to the device

The post's three code blocks are fragments of one program (the second and third continue from the first), so they
are kept together in one script, verbatim and in post order, each marked `# --- post block <k> ---`. It sends four
5 s compiles: the count objective and the `depth` objective on the heavy-hexagon design, then the calibrated and
uncalibrated compiles on Qiskit's `GenericBackendV2` (random error rates, so its numbers say nothing about real
hardware). It prints the reported metrics, its own recount with a coupler check, each equivalence label and reason,
and the summed two-qubit error rate of each calibration arm.

```bash
python count_vs_depth.py
```

Expected output:

```text
78 80
22 18
65 58
count (78, 22, 49, True)
count unverified
count equivalent on 16 random input states (not a proof)
depth (80, 18, 41, True)
depth unverified
depth equivalent on 16 random input states (not a proof)
78 78
0.12956920061794786 0.19150750557178797
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The new tests (`tests/test_snippets.py`) run the script end to end with the compile calls patched to return fixed,
hand-written CZ circuits with fixed metrics and labels; they call nothing. They check the recount (two-qubit gates,
layers, depth without `rz`), the objective option sent, that the calibrated arm is sent the full device and the
other only its description, the error sums, that a hand-written gate off the couplers is flagged, and the exit when
a job ends without a circuit.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compare the two objectives with Qiskit
on three circuits for IBM Fez.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime networkx matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

`run.py` and `plot.py` import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory. The full run
below bills 30 compiles at 30 s (15 compile-minutes); Step 1 bills 2 s.

#### Step 1: compile one circuit both ways

```python
import fourcolors
import circuitkit as ck
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

qc = ck.draper_adder(16)                  # a 16-bit adder: 32 qubits
fez = targets.from_qiskit(FakeFez())      # the device's description and its published calibration
comp = fourcolors.quantum.compiler
gates = comp.compile(qc, target=fez, time_budget_s=1, seed=1, verify="skip", objective="two_qubit")
depth = comp.compile(qc, target=fez, time_budget_s=1, seed=1, verify="skip", objective="depth")
for r in (gates, depth):
    print(ck.circuit_metrics(r.to_qiskit()))   # two_qubit_gates, two_qubit_depth, depth, gates_on_failed_couplers
```

A target is a description of the device (couplers, native gates, calibration), never a name. One second is enough to
see the two answers differ; the post's runs use 30 s.

#### Step 2: watch the trade-off as it is found

```python
job = comp.submit(qc, target=fez, time_budget_s=30, seed=1, verify="skip", objective="depth")
for res in job.incumbents():               # each better circuit as it is found, then the final result
    m = ck.circuit_metrics(res.to_qiskit())
    print(res.status, m["two_qubit_gates"], m["two_qubit_depth"])
```

Every incumbent is a complete, valid circuit for the chip. `job.best()` reads the best so far and `job.stop()` ends
the job and keeps it.

#### Step 3: give Qiskit the same seconds, and pick fairly

The Qiskit arm is `transpile(qc, target=FakeFez().target, optimization_level=3, seed_transpiler=s)` on the device as
published (its calibration as-is, failed couplers included), repeated with new seeds until the same seconds are
spent. From that one series of seeds we keep two picks, one per objective:

| Qiskit's pick from its seeds | is set against | judged on |
|---|---|---|
| the fewest two-qubit gates | ours with `objective="two_qubit"` | two-qubit gates |
| the smallest two-qubit depth | ours with `objective="depth"` | two-qubit depth |

That is generous to Qiskit twice over: best of many seeds, and a separate best for each metric. It also avoids the
unfair comparison of one compiler's depth pick against the other's gate pick.

#### Step 4: run everything and draw it

```bash
python run.py --out results/depth          # 3 circuits, seeds 1-5, 30 s, both objectives
python plot.py results/depth --figs figs
```

`plot.py` prints the table of medians, draws the figures, and writes `figs/selection.md`: which pairs the chart
shows, which it leaves out and why, and the line that goes under the chart.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check the circuit builders, that the gate and depth counter agrees with Qiskit's, that Qiskit's depth pick
is read from the published map's seeds with over-budget cells flagged, that each Qiskit pick is paired with our
matching objective, that the selection rule shows strict wins only, and the plumbing of `run.py` and `plot.py` on
fixed canned circuits.
