# Approximate QFT: decide which rotations to keep

**Read the post:** [Approximate QFT: decide which rotations to keep](https://4colors-research.com/insights/approximate-quantum-fourier-transforms/?utm_source=github&utm_medium=examples&utm_campaign=approximate-quantum-fourier-transforms&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=approximate-quantum-fourier-transforms&utm_content=readme-top)

Dropping small rotations from a quantum Fourier transform cuts its two-qubit gates. Choose the cutoff using the error you can afford. The scripts here build an exact and a truncated 16-qubit QFT, bound and sample the truncation error on your machine, compile both for the same target, and compare the compiler's own approximation setting with exact mode on an 8-qubit QFT.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=approximate-quantum-fourier-transforms&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Build, bound and compile a truncated QFT

Builds the exact 16-qubit QFT and one that keeps controlled phases up to qubit distance 4, prints the error bound and the smallest overlap with the exact QFT on two random input states, then compiles both for the same target with a 10 s budget each. It prints the two-qubit count the service reports, the same count recounted on your machine, and each verification label.

```bash
python truncated_qft.py
```

Expected output:

```text
1.9635912822928634
0.9732655708613275
exact 359
exact 359
exact unverified
truncated 179
truncated 179
truncated unverified
```

### 2. Compare truncation with the compiler's approximation

Compiles the exact 8-qubit QFT twice, in exact mode and with `max_approximation_error=0.01`, waits for each background check, and prints the two-qubit count, the verification label, the measured distance and the reason for the label.

```bash
python compiler_approximation.py
```

Expected output:

```text
0.0 74
0.0 verified None
0.0 the equivalence check proved the output equivalent to the input
0.01 74
0.01 verified None
0.01 the equivalence check proved the output equivalent to the input
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts end to end and check the bound, the recounted gates, the budgets and approximation settings sent, the approximate label read back, and the stop when no circuit comes back. They feed fixed, hand-written answers in place of the service and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile exact and textbook-approximate QFTs of up to 32 qubits with both compilers and score every output against the exact QFT with one sampled scorer.

### The process, step by step

Setup:

1. Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-aer qiskit-ibm-runtime networkx matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

#### Step 1: three kinds of QFT input

```python
import circuitkit as ck, check
qft = ck.qft(24)                 # exact: h and every controlled phase, no final swaps
aqft6 = check.aqft(24, 6)        # textbook AQFT: keep phases of angle >= pi/2**6
aqft10 = check.aqft(24, 10)      # keep phases >= pi/2**10
```

Sizes 8 to 32 qubits.

#### Step 2: compile, exact and approximate, with the same time budget

The target is a description of the device, never a name: Qiskit's FakeFez snapshot (156 qubits, heavy-hex) with its
published calibration, for both compilers.

```python
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())
comp = fourcolors.quantum.compiler
exact = comp.compile(qft, target=fez, time_budget_s=10, seed=1, approximation_mode="exact", verify="wait")
approx = comp.compile(qft, target=fez, time_budget_s=10, seed=1, approximation_mode="per_block", verify="wait")
print(approx.verification.label, approx.verification.distance,
      approx.to_qiskit().metadata["fourcolors"].get("approximation_spent"))
```

`per_block` never forces an approximation: when the exact answer is better it comes back, and its label can then be
`verified`. Read the label and the distance on every result.

Qiskit runs `transpile(optimization_level=3)` on FakeFez as published, retrying seeds until the same 10 s are spent,
at `approximation_degree` 1.0 (no approximation) and at 0.999999 and 0.9999 (its own approximate synthesis). Both
compilers also get the textbook AQFT inputs and compile them exactly.

#### Step 3: one scorer for both

`check.infidelity` measures how far a compiled circuit is from the exact QFT. It prepares random product inputs, each
qubit in one of the six Pauli eigenstates, runs the compiled circuit, then the exact inverse QFT on the qubits where
each input ended up, and reads how often everything comes back to |0>:

```python
r = check.infidelity(approx.to_qiskit(), ck.qft(24), n_inputs=8)
print(r["infidelity"], r["worst_infidelity"], r["active_qubits"])
```

Two details matter. Inputs like |+> are needed: with only 0/1 inputs a stray Z gate at the start is invisible.
And a matrix-product-state simulation keeps this cheap at 32 qubits, because the QFT creates little entanglement.
It is a sampled estimate, not a proof of equivalence; the service's own verification record is shown beside it.

#### Step 4: run, then match at the same distance

```bash
python run.py --out results/aqft
python plot.py results/aqft --figs figs
```

For each Qiskit configuration, the match is our configuration of the same size with the fewest two-qubit gates whose
measured infidelity is the same or smaller. For ours, the worst seed's infidelity counts; for Qiskit, its best seed's.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that an exact circuit scores zero and a dropped phase scores above zero, that a Z error at the input
is invisible to 0/1 inputs and caught by the |+>-type ones, that a routed circuit with a shuffled layout and an
ancilla still scores as exact, that the MPS and statevector simulations agree, that the AQFT inputs drop the right
phases and sizes above 32 are refused, that the matching rule shows only pairs where ours has fewer gates at the same
or smaller distance (worst seed for us, best for Qiskit), and run the scripts' plumbing on fixed canned results.
