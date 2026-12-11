# Reading compiled quantum circuits gate by gate

**Read the post:** [Reading compiled quantum circuits gate by gate](https://4colors-research.com/explore/inspecting-compiled-circuits/?utm_source=github&utm_medium=examples&utm_campaign=inspecting-compiled-circuits&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=inspecting-compiled-circuits&utm_content=readme-top)

Read the mapping, metrics and verification result before reading individual gates. A correct compiled circuit can
look very different from its input. The scripts here compile a GHZ circuit, a parity block and a parameterized
block with the 4colors Quantum Compiler and read each result the way the post does: metrics, both layouts, the
verification label, and a check of the compiled circuit on your own machine.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=inspecting-compiled-circuits&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile and read the result, follow your qubits, read the verification label

The post's first three snippets are one program, so they are one script, in post order. It compiles a five-qubit
GHZ circuit for a bundled 156-qubit heavy-hex design with a 1 s budget, prints the metrics, both layouts and the
first verification label, moves a two-qubit observable onto the device through the result's layout, and waits for
the final verification label.

```bash
python read_result.py
```

Expected output:

```text
4
4
[4, 3, 2, 1, 0]
[4, 3, 2, 1, 0]
pending
OrderedDict([('rz', 12), ('sx', 9), ('cz', 4), ('x', 3)])
[0, 4]
[0, 4]
verified the equivalence check proved the output equivalent to the input
```

### 2. Inspect one block

Compiles a parity block (compute, act, uncompute; six CNOTs) for a four-qubit line given inline, and prints the
native two-qubit count, both layouts and the compiled block, to read gate by gate.

```bash
python parity_block.py
```

Expected output:

```text
8
[0, 2, 3, 1]
[0, 2, 3, 1]
global phase: 7π/4
   ┌───────┐                                                          »
0 ─┤ Rz(π) ├───────────■──────────────────────────────────────────────»
  ┌┴───────┴┐  ┌────┐  │ ┌────┐   ┌────┐    ┌───────┐                 »
1 ┤ Rz(π/2) ├──┤ √X ├──■─┤ √X ├─■─┤ √X ├─■──┤ Rz(0) ├─────────────────»
  └──┬────┬─┘┌─┴────┴┐   └────┘ │ ├────┤ │ ┌┴───────┴─┐┌────┐   ┌────┐»
2 ───┤ √X ├──┤ Rz(π) ├──────────■─┤ √X ├─■─┤ Rz(-π/2) ├┤ √X ├─■─┤ √X ├»
     └────┘  └───────┘            └────┘   └──────────┘└────┘ │ └────┘»
3 ────────────────────────────────────────────────────────────■───────»
                                                                      »
«                                                                         »
«0 ─────────────────────────────────────────────────────────────────────■─»
«                                                ┌────┐          ┌────┐ │ »
«1 ──────────────────────────────────────────■───┤ √X ├────────■─┤ √X ├─■─»
«  ┌─────────────┐┌────┐   ┌──────────┐┌───┐ │ ┌─┴────┴┐┌────┐ │ ├────┤   »
«2 ┤ Rz(-2.3416) ├┤ √X ├─■─┤ Rz(-π/2) ├┤ X ├─■─┤ Rz(π) ├┤ √X ├─■─┤ √X ├───»
«  └─────────────┘└────┘ │ └──────────┘└───┘   └───────┘└────┘   └────┘   »
«3 ──────────────────────■────────────────────────────────────────────────»
«                                                                         »
«                               
«0 ─────────────────────────────
«  ┌─────────┐┌────┐┌──────────┐
«1 ┤ Rz(π/2) ├┤ √X ├┤ Rz(-π/2) ├
«  └─────────┘└────┘└──────────┘
«2 ─────────────────────────────
«                               
«3 ─────────────────────────────
«                               
```

### 3. Debug parameterized circuits

Compiles the same block with a free angle `theta`, prints the parameter names to bind, and checks on your machine
that the compiled circuit and the input are the same operation at two generic angles.

```bash
python parameterized_block.py
```

Expected output:

```text
['theta']
0.37 True
1.91 True
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the three scripts end to end and checks what they print: that the observable follows
the final layout, that the parity block is built as described, and that the parameter check accepts a correct
answer and rejects one with the angle doubled. The tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compare three compilers on one circuit
and open the outputs gate by gate.

### Step by step

#### Setup

1. Install the client and the tools, and point the client at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime qiskit-aer qiskit-qasm3-import networkx pytest
pip install pytket pytket-qiskit
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

The scripts import `../../shared/examplekit.py` and `../../shared/circuitkit.py`; run them from this directory.

#### Step 1: freeze the device

```bash
python snapshot.py --backend fake:FakeKingston --out snap       # or ibm:<device> with your IBM account
```

`snapshot.py` writes the device's Qiskit Target as published (what Qiskit gets) and the 4colors description of
the same device with the same calibration (what the 4colors compiler gets), with the UTC time and the sha256 of both
files. Every later step reads this snapshot, so every arm sees the same numbers, however long the runs take.

#### Step 2: compile with every arm

```bash
python run.py --snapshot snap --out out --arms rivals --circuits bv-n48
python check.py out/<device>
python run.py --snapshot snap --out out --arms ours --circuits bv-n48
```

The first line runs Qiskit at levels 2 and 3 (seeds 1 to 5, each with its own wall time), Qiskit level 3 with new
seeds until 1 s and 10 s are spent, and TKET's default pass if it is installed. `check.py` checks each output and
measures its distance from the input. The last line compiles with the 4colors compiler, once with no time budget
and once each with 1 s and 10 s, seeds 1 to 3, with the approximation bound read from the rivals' measured
distances:

```python
import fourcolors
import snapshot, circuits

qiskit_target, device, meta = snapshot.load("snap")
qc = circuits.build("bv-n48")
res = fourcolors.quantum.compiler.compile(qc, target=device, seed=1, approximation_mode="exact")
print(res.metrics["two_qubit_gates"], res.billed_s, res.job.id)
```

Every output is stored in full: the QASM, the initial layout, the time it used and the version.

#### Step 3: open the outputs

```bash
python inspect_cell.py out/<device>/bv-n48 --out inspect
python select_cells.py inspect/<device> --out inspect/<device>/selection.md
```

`inspect_cell.py` counts every output with `sbs.py`, classifies its blocks, replays the moves from the initial
layout, and writes heat maps and timelines as SVG, on one shared scale per circuit. `select_cells.py`
applies the selection rule and writes which pairings are shown and why the others are left out.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the counting and the pipeline; they do not call the service
```

The tests check the QASM reader, the counts against Qiskit's own on random tiny circuits, the block classes (CNOT,
SWAP, CNOT then SWAP, ZZ then SWAP), the move replay and the figures; that the Cuccaro adder adds, the lattice and
chain circuits have the stated edge counts, and the 32-qubit chain fits the chip; that the approximation bound is
never looser than any rival's measured distance and that a cell with an unmeasured distance compiles nothing; that
the checks pass correct outputs and catch a wrong secret or a perturbed gate; that the selection rule shows only
strict, checked wins; and the whole pipeline on two tiny circuits with fixed canned 4colors results.
