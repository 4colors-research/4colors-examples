# Better quantum hardware results with matched compile budgets

**Read the post:** [Better quantum hardware results with matched compile budgets](https://4colors-research.com/insights/same-compile-time-quantum-hardware/?utm_source=github&utm_medium=examples&utm_campaign=same-compile-time-quantum-hardware&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=same-compile-time-quantum-hardware&utm_content=readme-top)

On IBM hardware, the post compares how often circuits compiled by the 4colors Quantum Compiler and by Qiskit level
3 return the right answer when both compilers get the same compile time. The script here compiles a 48-qubit
Bernstein-Vazirani circuit and a 16-qubit ZZ feature map both ways, giving the 4colors Quantum Compiler Qiskit's
measured time (or 1 s, the Python package's minimum), runs both on your IBM device, and scores the difference.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=same-compile-time-quantum-hardware&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" qiskit-ibm-runtime
export FOURCOLORS_API_KEY=...        # the key from your account page
```

The script also needs an IBM Quantum account saved for `QiskitRuntimeService()`, and steps 2 and 3 use QPU time
on it.

## Run it

### 1. Compile in Qiskit's time, count correct answers, score a mirror

The post's three Reproduce steps are one program (steps 2 and 3 reuse step 1's device, circuits and target), so
they are one script, in post order. Step 1 times Qiskit's level 3 compile of the Bernstein-Vazirani circuit for the
least busy IBM device and gives the 4colors Quantum Compiler that time; it prints both two-qubit counts and the
verification label. Step 2 runs each compiled circuit twice in one hardware job and prints the share of shots that
read the hidden string, the z value of the difference and the two repeat checks. Step 3 does the same for mirrors of
the compiled feature map, scored on returns to all zeros.

```bash
python matched_budget_hardware.py
```

Expected output:

This script needs an IBM Quantum account and QPU time, so no output is shown here: what it prints depends on the device and on the day's calibration. The post shows the results of our runs.

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end with Qiskit's offline fake device FakeFez in place of the IBM
account: the circuits it builds, the budgets it sends, the hardware jobs it submits, the rates and z values it
prints from fixed counts, that both mirrors use only device gates and measure the qubits they use, and the branch
for a job that ends without a circuit. The tests feed fixed, hand-written answers and counts and call nothing.
