# Read a compiled circuit’s verification result

**Read the post:** [Read a compiled circuit’s verification result](https://4colors-research.com/explore/verifying-compiled-quantum-circuits/?utm_source=github&utm_medium=examples&utm_campaign=verifying-compiled-quantum-circuits&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=verifying-compiled-quantum-circuits&utm_content=readme-top)

A basis-state test can miss a phase error. Choose a verification method that matches the operation, and read what its result actually proves. The scripts here show two faults that a basis test misses, read the Compiler's verification label, layouts and metrics, check a small compiled circuit yourself on random input states, compare an exact and a per-block compile, and check a 60-qubit parameterized compile at Clifford angles.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=verifying-compiled-quantum-circuits&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Choose a check that can see the fault

Plain Qiskit, no compile: compares the Toffoli with Qiskit's relative-phase Toffoli, and a five-qubit QFT with one
that drops phases beyond distance 3, by exact operator, basis probabilities and normalized trace overlap.

```bash
python fault_checks.py
```

Expected output:

```text
(False, True, 0.5)
(False, True, 0.9964)
```

### 2. Read the returned label

Compiles an eight-qubit compute-phase-uncompute circuit for a bundled 156-qubit heavy-hex design with a 1 s budget
and `verify="wait"`, and prints the verification label and reason, the initial and final layouts and the two-qubit
count.

```bash
python read_label.py
```

Expected output:

```text
verified
the equivalence check proved the output equivalent to the input
[38, 50, 28, 29, 26, 27, 49, 25]
[49, 38, 29, 28, 27, 26, 50, 25]
52
```

### 3. Check the returned circuit yourself

Compiles a three-qubit circuit for a five-qubit line with a 1 s budget, then runs two random input states through
your circuit and the compiled one, placing each input at the initial layout and reading at the final layout. It
prints the overlap for each.

```bash
python check_it_yourself.py
```

Expected output:

```text
1.0
1.0
```

### 4. Read metrics and verification together

Compiles a five-qubit QFT twice with a 1 s budget, exactly and with per-block approximation allowed, and prints each
result's metrics, label and exactness, then whether the two circuits are identical.

```bash
python metrics_and_verification.py
```

Expected output:

```text
exact 26 21
exact verified
exact exact
per_block 26 21
per_block verified
per_block exact
False
```

### 5. Check a large parameterized circuit at Clifford angles

Compiles a two-layer, 60-qubit ring ansatz for a 60-qubit line with a 5 s budget, then binds both circuits to three
sets of Clifford angles and compares where each sends every single-qubit X and Z, signs and layouts included.

```bash
python clifford_check.py
```

Expected output:

```text
['beta[0]', 'beta[1]', 'gamma[0]', 'gamma[1]']
unverified
The compiled circuit acts on 60 qubits; the exact check covers up to 10
[True, True, True]
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The new tests (`tests/test_snippets.py`) run `fault_checks.py` as printed and the four compile scripts end to end with
the compile calls patched to return fixed, hand-written answers (the input unchanged, or a circuit written by hand
on other wires or deliberately broken) with fixed labels and layouts; they call nothing. They check that your own
checks accept a correct answer on any wires and reject a dropped phase, a wrong layout and swapped parameters, the
options sent, and the exit when a job ends without a circuit.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile QFT and QAOA circuits exactly and
with per-block approximation and record each verification label.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime networkx matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

`run.py` and `plot.py` import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory. Each step below
bills its budget (10 s); the check itself is not charged, but `verify="wait"` returns only once it has finished.

#### Step 1: a circuit small enough to prove

A 6-qubit quantum Fourier transform (QFT) on a 2 x 3 grid chip, with the result returned only when its label is
decided:

```python
import fourcolors
import circuitkit as ck

chip = ck.custom_target(6, [[0, 1], [1, 2], [3, 4], [4, 5], [0, 3], [1, 4], [2, 5]])
# {"format_version": 2, "n_qubits": 6, "two_qubit_gate": "cz", "directed": False, "couplers": [[0, 1], ...]}
qc = ck.qft(6)
res = fourcolors.quantum.compiler.compile(qc, target=chip, time_budget_s=10, seed=1, verify="wait",
                                          approximation_mode="exact")
v = res.verification
print(v.label, v.method, v.distance, v.reason)
```

A custom chip is a description: qubits, couplers and the native two-qubit gate.

#### Step 2: allow a small approximation, and read the distance

The QFT is full of controlled phases with tiny angles, which is where an approximation can save gates. Allow each
two-qubit block a small error, on a 156-qubit heavy-hex device with its published calibration:

```python
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())     # the device's description and its published calibration
res = fourcolors.quantum.compiler.compile(ck.qft(20), target=fez, time_budget_s=10, seed=1, verify="wait",
                                          approximation_mode="per_block")
print(res.verification.label, res.verification.distance,
      res.to_qiskit().metadata["fourcolors"]["approximation_spent"])
```

`per_block` is approximate on purpose: it may drop gates that are close to the identity. If the label comes back
`approximate`, the distance is what the check measured, within the bound; if the exact answer won, it can come back
`verified`.

#### Step 3: a circuit past what the check can decide

A 100-qubit QAOA circuit (p = 1 on a random 3-regular graph), exact as input, on the same device:

```python
import examplekit
big = ck.qaoa_maxcut(100, examplekit.random_regular(100, 3, seed=100), p=1)
res = fourcolors.quantum.compiler.compile(big, target=fez, time_budget_s=10, seed=1, verify="wait",
                                          approximation_mode="exact")
print(res.verification.label, res.verification.reason)
```

If the check cannot decide in its time, the label is `unverified` and `reason` says why. That is a statement about
the check, not about the circuit. A checker for larger circuits is in development.

#### Step 4: the default flow, in the background

`verify` defaults to `"background"`: the result returns at once with the label `pending`, and you read the decided
label later.

```python
res = fourcolors.quantum.compiler.compile(ck.qft(20), target=fez, time_budget_s=10, seed=1)
print(res.verification.label)                       # pending
v = res.wait_verification(timeout=900)              # or res.refresh() whenever you look again
print(v.label, v.distance, v.reason)
```

#### Step 5: check a small one yourself

For a few qubits you need no one's word: compare the compiled circuit with the input in Qiskit, on the input's qubits
with every other chip qubit starting in |0>:

```python
import run
small = fourcolors.quantum.compiler.compile(qc, target=chip, time_budget_s=10, seed=1, verify="skip")
print(run.local_check(small.to_qiskit(), qc))       # (equivalent up to a global phase?, 1 - process fidelity)
```

`Operator.from_circuit` follows the compiled circuit's layout, so routing is covered. The matrix has 4^qubits
entries, so this is for small circuits only.

#### Step 6: run everything and print the table

```bash
python run.py --out results/verify        # QFT 6 and 20, QAOA 100; exact and per_block; seeds 1-3; 10 s
python plot.py results/verify --figs figs
```

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that the QFT builder matches Qiskit's QFT, that the grid chip is connected, that the local check
passes a correct compiled circuit and fails a perturbed one, that no QFT above 32 qubits is built, that Qiskit's
counts are kept only where its distance was measured, and the plumbing of `run.py` and `plot.py` on fixed canned
circuits.
