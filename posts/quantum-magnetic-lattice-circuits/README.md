# Reduce two-qubit depth in Hamiltonian simulation circuits

**Read the post:** [Reduce two-qubit depth in Hamiltonian simulation circuits](https://4colors-research.com/insights/quantum-magnetic-lattice-circuits/?utm_source=github&utm_medium=examples&utm_campaign=quantum-magnetic-lattice-circuits&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-magnetic-lattice-circuits&utm_content=readme-top)

On IBM's large Hamiltonian-simulation circuits, the post compares the mean two-qubit depth of the 4colors Quantum
Compiler with IBM's at matched compile times. The script here builds one time step of a transverse-field Ising
model on an 8 by 8 square lattice, compiles it at the study's 8 s budget, recounts its two-qubit depth with Qiskit,
and repeats the study's ladder of budgets and seeds on it.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-magnetic-lattice-circuits&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile one time step, then budgets and repeated runs

The post's two Reproduce steps are one program (step 2 reuses step 1's `circuit` and `target`), so they are one
script, in post order. Step 1 compiles the lattice step for a bundled 156-qubit heavy-hex design with an 8 s budget
and prints the status, the CZ count, the CZ depth, Qiskit's recount of that depth and the verification label. Step
2 compiles it again at 1, 3 and 8 s with seeds 42 to 44, one job each, and prints the CZ depth of each.

```bash
python lattice_depth.py
```

Expected output:

```text
finished
428
45
45
pending
1 42 45
1 43 56
1 44 55
3 42 45
3 43 64
3 44 60
8 42 58
8 43 64
8 44 55
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end and checks the lattice model (112 bonds in four layers of
disjoint nearest-neighbor pairs, 64 field rotations), the budgets and seeds of every compile, what it prints, and
both branches for a job that ends without a circuit. The tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile a 2D magnet on a heavy-hex chip
and compare it with Qiskit at the same seconds.

### Step by step

#### Setup

1. Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime networkx matplotlib pyyaml pytest scipy
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

Run the scripts from this directory (they import `../../shared/examplekit.py` and `../../shared/circuitkit.py`).

#### Step 1: build one Trotter step and look at its structure

```python
import tfim

qc = tfim.circuit(7, 8, steps=1)               # open 7 x 8 grid: 56 qubits, 97 bonds, measured
print(len(tfim.bonds(7, 8)), tfim.logical_floor(7, 8, 1))        # 97 bonds, 194 two-qubit gates with no routing
print({k: len(v) for k, v in tfim.matchings(7, 8).items()})       # the 4 layers
print(max(tfim.degrees(7, 8).values()))                            # 4: more than any heavy-hex qubit has
```

The boundaries are **open**: the lattice ends at its edges. A periodic lattice (wrapping around, as many physics
papers use) has more bonds and long-range ones on a planar chip, and is harder; this post does not claim anything
about it.

#### Step 2: compile it with a time budget

```python
import fourcolors
from fourcolors.quantum import targets
from qiskit_ibm_runtime.fake_provider import FakeFez

fez = targets.from_qiskit(FakeFez())          # the device's description and its published calibration
res = fourcolors.quantum.compiler.compile(qc, target=fez, time_budget_s=10, seed=1,
                                          approximation_mode="exact", verify="wait")
out = res.to_qiskit()
print(res.metrics["two_qubit_gates"], res.verification.label)
```

#### Step 3: the same seconds for Qiskit, and the whole comparison

```bash
python run.py --out results/magnet      # grids 4x4, 6x6, 7x8, 8x8; 1 and 2 steps; seeds 1-3; 10 s
python plot.py results/magnet --figs figs
```

Qiskit gets `transpile(optimization_level=3)` with new seeds until the same 10 s are spent (on as many streams as
the plan has compile threads), on FakeFez with its published calibration as-is. The bar 4colors must clear is the
lower of Qiskit's best trial and its first (one default call). Both compiles are exact; Qiskit's default
`approximation_degree` 1.0 is exact on this circuit.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

They check the open grid's bonds, that the four matchings partition them with no qubit used twice in one layer,
the degree, that one step equals the Trotter product exactly (operator check on a 2 x 2 grid), that the circuit is
the report card's `tfim2d` gate for gate, the selection rule, and the plumbing of `run.py` and `plot.py` on a fixed
canned result.
