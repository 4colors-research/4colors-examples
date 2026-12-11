# Compiler results on IBM Kingston and IBM Fez

**Read the post:** [Compiler results on IBM Kingston and IBM Fez](https://4colors-research.com/insights/quantum-compiler-ibm-hardware-results/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compiler-ibm-hardware-results&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compiler-ibm-hardware-results&utm_content=readme-top)

Correct-answer rates on IBM Kingston and IBM Fez for the 4colors Quantum Compiler, Qiskit and IBM's AI transpiler,
with the conditions of each test. The script here follows the post's two tests: it compiles a 48-qubit
Bernstein-Vazirani circuit for your IBM device with a fixed 3 s budget, then compiles a 16-qubit ZZ feature map in
the time Qiskit level 3 takes, runs both compiled feature maps as mirrors on the device and scores them.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compiler-ibm-hardware-results&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime
export FOURCOLORS_API_KEY=...        # the key from your account page
```

The script also needs an IBM Quantum account saved for `QiskitRuntimeService()`, and Example 2 uses QPU time on it.

## Run it

### 1. A fixed 3 s budget, then a mirror within Qiskit's compile time

The post's two examples are one program (Example 2 reuses Example 1's device and target), so they are one script,
in post order. Example 1 compiles the Bernstein-Vazirani circuit for the least busy IBM device with a 3 s budget and
prints its two-qubit count, the billed seconds and the verification label. Example 2 compiles the feature map with
Qiskit's measured time (or 1 s, the Python package's minimum), runs each mirror twice in one hardware job, and
prints the two return rates and the z value of their difference.

```bash
python ibm_hardware_examples.py
```

Expected output:

This script needs an IBM Quantum account and QPU time, so no output is shown here: what it prints depends on the device and on the day's calibration. The post shows the results of our runs.

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end with Qiskit's offline fake device FakeFez in place of the IBM
account: the circuits it builds, the budgets it sends, the hardware job it submits, the rates and z value it prints
from fixed counts, that both mirrors use only device gates and measure the qubits they use, and the branch for a
job that ends without a circuit. The tests feed fixed, hand-written answers and counts and call nothing.
