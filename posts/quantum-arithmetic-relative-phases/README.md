# When relative-phase gates help quantum arithmetic

**Read the post:** [When relative-phase gates help quantum arithmetic](https://4colors-research.com/insights/quantum-arithmetic-relative-phases/?utm_source=github&utm_medium=examples&utm_campaign=quantum-arithmetic-relative-phases&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-arithmetic-relative-phases&utm_content=readme-top)

Relative-phase Toffolis can reduce arithmetic cost when the extra phases cancel. A truth table alone cannot
establish that they do. The first two scripts check this on your machine with exact Qiskit simulation, on a small
compute-act-uncompute block and on two textbook adders; the third compiles the two-bit Cuccaro adder with exact and
with relative-phase Toffolis using the 4colors Quantum Compiler and prints what each costs.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-arithmetic-relative-phases&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Check phases on a superposition

Builds a four-qubit block that computes a conjunction onto a helper, uses it, and uncomputes it, with exact and
with relative-phase Toffolis, and prints the overlap of the two output states for a safe action and for one that
breaks the cancellation. Local simulation only; it calls no service.

```bash
python phase_block_check.py
```

Expected output:

```text
True 1.0
False 0.5
```

### 2. Two adders, two outcomes

Replaces every Toffoli in Qiskit's Cuccaro and Vedral-Barenco-Ekert adders with a relative-phase Toffoli, and prints
whether the truth table still holds on every basis input and the overlap with the exact adder on a superposition of
all inputs. Local simulation only; it calls no service.

```bash
python adder_phase_check.py
```

Expected output:

```text
Cuccaro, 2 bits True 1.0
Cuccaro, 3 bits True 1.0
Vedral-Barenco-Ekert, 2 bits True 0.559017
```

### 3. Compile an arithmetic block

Compiles the two-bit Cuccaro adder twice, with exact and with relative-phase Toffolis, for a bundled 156-qubit
heavy-hex design in a 1 s job each, waits for each verification label, and prints the two-qubit count, two-qubit
depth and label of each.

```bash
python compile_adder.py
```

Expected output:

```text
exact Toffolis
33
30
verified the equivalence check proved the output equivalent to the input
relative-phase Toffolis
28
27
verified the equivalence check proved the output equivalent to the input
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the two simulation scripts as printed and checks their overlaps, and runs
`compile_adder.py` end to end: the two inputs it builds, the budget of each compile, what it prints, and the branch
for a job that ends without a circuit. The compile tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile 100-qubit adders on a heavy-hex
chip and check that the compiled adder adds.

### Step by step

#### Setup

1. Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime qiskit-aer networkx matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

Run the scripts from this directory (they import `../../shared/examplekit.py` and `../../shared/circuitkit.py`).

#### Step 1: build a 100-qubit adder

```python
import adders

qc = adders.circuit("cuccaro", 49)        # cin + a (49) + b (49) + cout = 100 qubits, Toffolis kept as ccx
print(qc.num_qubits, sum(1 for i in qc.data if i.operation.name == "ccx"))
```

The block has no measurements: it is the arithmetic a larger algorithm would call.

#### Step 2: compile it with a time budget

```python
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())     # the device's description and its published calibration
res = fourcolors.quantum.compiler.compile(qc, target=fez, time_budget_s=10, seed=1,
                                          approximation_mode="exact", verify="wait")
out = res.to_qiskit()                    # its layout says where every input bit starts and ends
print(res.metrics["two_qubit_gates"], res.verification.label)
```

#### Step 3: check the adder adds

```python
print(adders.check(out, "cuccaro", 49, trials=8))   # {"adder_check": "returns_sum", ...}
```

`check` draws random a, b and carry-in, sets them with X gates on the physical qubits the layout gives, runs the
compiled circuit on Aer's matrix-product-state simulator and compares every shot with a + b. A basis input stays
close to a basis state throughout, so this is cheap at 100 qubits. It is evidence on the inputs tried, not a proof
for every input; the service's own label is reported beside it (above 10 active qubits most compiles are
`unverified`: not proved, not wrong).

#### Step 4: the whole comparison

```bash
python run.py --out results/adders       # Cuccaro and VBE, 3 sizes each up to 100 qubits, seeds 1-3, 10 s
                                         # (and 60 s for the 100-qubit adders)
python plot.py results/adders --figs figs
```

Qiskit gets `transpile(optimization_level=3)` on FakeFez with its published calibration as-is, new seeds until the
same budget is spent (on as many streams as the plan has compile threads); the bar is the lower of its best trial
and its first. Qiskit's picks are rebuilt from their seeds and checked the same way.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

They check that both adders add every 3-bit input exactly (statevector), that the largest sizes are 100 qubits,
that the sum check passes Qiskit's compiled adder and catches a wrong one, the selection rule (a wrong sum is never
shown), and the plumbing of `run.py` and `plot.py` on a fixed canned result.
