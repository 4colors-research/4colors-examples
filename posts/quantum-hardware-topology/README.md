# How a hardware graph changes circuit compilation

**Read the post:** [How a hardware graph changes circuit compilation](https://4colors-research.com/insights/quantum-hardware-topology/?utm_source=github&utm_medium=examples&utm_campaign=quantum-hardware-topology&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-hardware-topology&utm_content=readme-top)

Device graphs change circuit gate counts. Compare working coupling graphs on the circuits and metrics your experiment uses. The scripts here compile three 16-qubit circuits (an Ising step, QAOA on a 3-regular graph and the QFT) for five 16-qubit graphs, and then read one compile against its graph: the no-routing cost, which interactions start on adjacent qubits, the final layout, a recount and a coupler check.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-hardware-topology&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" networkx
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile the comparison yourself

Builds the line, ring, 4x4 grid, degree-3 tree and heavy-hex cell as coupler lists, and the three circuits, and
compiles each circuit for each graph with a 10 s budget and seed 1: 15 compiles, at most 150 s of billed time.
It prints the two-qubit count and two-qubit depth of each.

```bash
python compare_graphs.py
```

Expected output:

```text
Ising line 86
Ising line 14
Ising ring 71
Ising ring 17
Ising grid 48
Ising grid 12
Ising tree 82
Ising tree 23
Ising cell 61
Ising cell 14
QAOA line 116
QAOA line 27
QAOA ring 83
QAOA ring 18
QAOA grid 61
QAOA grid 14
QAOA tree 99
QAOA tree 29
QAOA cell 82
QAOA cell 19
QFT line 345
QFT line 85
QFT ring 344
QFT ring 116
QFT grid 328
QFT grid 108
QFT tree 422
QFT tree 208
QFT cell 362
QFT cell 183
```

### 2. Read a compile against its graph

Compiles the Ising circuit for the line with a 10 s budget, then prints the no-routing cost, the reported count, how
many interactions are adjacent at the start, the final layout, and whether a recount and a coupler check agree.

```bash
python read_compile.py
```

Expected output:

```text
48
86
10
[9, 8, 2, 1, 14, 7, 6, 0, 13, 12, 5, 4, 15, 11, 10, 3]
True
True
```

### 3. Repeat the QAOA and QFT rows with three seeds

One compile per entry is a single draw of a time-budgeted search. `repeat_seeds.py` compiles the QAOA and QFT
circuits on all five graphs with seeds 1, 2 and 3 (30 compiles of 10 s, at most 300 s billed), prints each count and
depth, then the median and range per entry, and writes every compile to a JSON-lines file. The post's QAOA and QFT
figures are the medians of such a run.

```bash
python repeat_seeds.py --out repeat_seeds.jsonl
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The new tests (`tests/test_snippets.py`) run both scripts end to end with the compile calls patched to return fixed,
hand-written answers (the input unchanged with fixed metrics, or a few CZ gates on the line); they call nothing.
They check that the five graphs have the shapes the post describes (coupler counts, the tree has no cycle, the cell
has one 12-qubit cycle and four pendant qubits), that the circuits have the post's interactions, the 15 calls sent,
that the recount and coupler check reject a wrong count and an off-line gate, and the exit when a job ends without
a circuit.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compare custom chip shapes on
chemistry, QAOA, Bernstein-Vazirani and adder circuits.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" networkx matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

`run.py` and `plot.py` import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory.

#### Step 1: describe a chip

```python
import chips
from fourcolors.quantum import targets

chip = chips.heavy_hex(3, 7)      # 3 lines of 7 qubits, 4 bridge qubits: 25 qubits, max degree 3
print(chip["format_version"], chip["n_qubits"], len(chip["couplers"]), chip["couplers"][:3])

# what chips.heavy_hex builds, with no helper at all:
same = targets.build_description(25, "cz", ("rz", "sx", "x"), chip["couplers"])
```

A target is a description: the format version, the qubit count, the native two-qubit gate (and one-qubit gates)
and the couplers, or `"all_to_all"`. There is no device name anywhere. `chips.py` builds grids, rings, ladders,
heavy-hex patches and all-to-all chips this way.

For full-size device classes, the client ships design lattices, each with its own native gate set and no
calibration:

```python
print(targets.design_names())     # heavy_hex_156_cz, square_108_cz, square_54_prx, all_to_all_56_u1q, ...
hh156 = targets.design_lattice("heavy_hex_156_cz")
print(hh156.description["n_qubits"], hh156.calibration)    # 156 None
```

#### Step 2: build the circuits

```python
import examplekit, circuitkit as ck

qaoa = ck.qaoa_maxcut(16, examplekit.random_regular(16, 3, seed=16), p=1)   # 16 qubits
bv = ck.bernstein_vazirani("1" * 15)                                     # 16 qubits, the full star
adder = ck.draper_adder(8)                                               # 16 qubits
chem = ck.uccsd(6, 4, seed=1)                                            # LiH STO-3G register: 12 qubits
print(ck.circuit_metrics(chem)["two_qubit_gates"])
```

`ck.uccsd` builds the UCCSD ansatz by hand (Jordan-Wigner, singles and doubles, Hartree-Fock reference), so the
post needs no chemistry package. The amplitudes are fixed and seeded, not optimized: the circuit has the
structure and gate cost of UCCSD on the LiH register, which is what the compiler sees. The Hartree-Fock reference
matters: without it every excitation acts on the vacuum as zero and the circuit is the identity on |0...0>
(the unit tests check both).

#### Step 3: compile on each chip with a time budget

```python
import fourcolors

for name, build in chips.TAX_CHIPS.items():
    res = fourcolors.quantum.compiler.compile(chem, target=build(), time_budget_s=10, seed=1,
                                              approximation_mode="exact", verify="skip")
    print(name, ck.circuit_metrics(res.to_qiskit())["two_qubit_gates"], res.billed_s)

res = fourcolors.quantum.compiler.compile(chem, target=hh156, time_budget_s=10, seed=1,
                                          approximation_mode="exact", verify="skip")
```

`time_budget_s` is the one knob: the service returns the best circuit it found by then. The Qiskit arm gets the
same chip as a Qiskit `Target` (`chips.qiskit_target`: same couplers in both directions, same native gates, no
error rates) and runs `transpile(optimization_level=3)` with new seeds until the same number of seconds is spent,
keeping the best.

#### Step 4: try a chip that is too big

```python
from fourcolors.errors import InvalidRequest, JobFailed
try:
    fourcolors.quantum.compiler.compile(bv, target=chips.grid(20, 20), time_budget_s=10)
except (InvalidRequest, JobFailed) as err:
    print(err.code, err.field, err.message)
```

#### Step 5: run the whole comparison and draw it

```bash
python run.py --out results/chips       # parts tax, scale and design; 10 s; seeds 1..5
python plot.py results/chips --figs figs
```

`plot.py` prints the tables below, writes the figures and writes `figs/selection.md` (which Qiskit cells are shown,
and the line under each chart).

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that every chip is a valid, connected format version 2 description with the right shape (the
heavy-hex patch has 25 qubits and degree at most 3), that the Qiskit target has the same couplers and native gates
for each design lattice, that the adder adds, that the UCCSD builder has the 92 LiH excitations, keeps particle
number and spin, and is the identity on |0...0> without its reference state, that the selection rule shows Qiskit
only where ours strictly leads, and the plumbing of `run.py` and `plot.py` on fixed canned results.
