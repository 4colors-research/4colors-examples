# How to measure whether a quantum circuit returns useful answers

**Read the post:** [How to measure whether a quantum circuit returns useful answers](https://4colors-research.com/explore/measuring-quantum-output-quality/?utm_source=github&utm_medium=examples&utm_campaign=measuring-quantum-output-quality&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=measuring-quantum-output-quality&utm_content=readme-top)

On IBM Kingston, a 48-qubit Bernstein-Vazirani circuit compiled by 4colors returned the right string more often than the Qiskit level 3 compile of the same circuit. The scripts here compile a small Bernstein-Vazirani circuit with a known answer, check the bit order on an ideal simulation, compile it with Qiskit and with 4colors in the same time, build a mirror test from a compiled circuit and its inverse, and score shot counts with a Wilson interval.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=measuring-quantum-output-quality&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile, check the bit order, compile in the same time, build a mirror test

Compiles a 3-bit Bernstein-Vazirani circuit hiding `110` with a 1 s budget and prints its two-qubit count, depth, initial layout and verification label. It then checks the bit order on an ideal local simulation, times a Qiskit level 3 compile for a 57-qubit heavy-hex stand-in device and gives the Compiler the same time (at least 1 s), and compiles a 4-qubit forward circuit, then appends its exact inverse locally to build a mirror test that keeps every entangling gate. The post shows this code as four blocks of one session (steps 1 to 4); they are kept in one script, in post order, each marked `# --- post block <k> ---`.

```bash
python compile_and_mirror.py
```

Expected output:

```text
2
8
[3, 0, 2, 1]
pending
{'110': 1000}
1.0
1.7010409319773316
2
2
1.555
0
pending
```

### 2. Score the shots with an interval

Computes the success rate and the 95% Wilson interval for each compiler's shot counts from the post's hardware run, in plain Python. It makes no 4colors call.

```bash
python wilson_interval.py
```

Expected output:

```text
4colors 0.14275 0.1322515920928053 0.1539339553074714
Qiskit level 3 0.0455 0.039466146317972656 0.05240601965382802
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts end to end and check the metrics and layout printed, that the ideal counts read the hidden string in the right bit order and a reversed decoder reads zero, the budgets sent (the same time as Qiskit, at least 1 s), the stop when no circuit comes back, and the Wilson intervals, including zero and all successes. They feed fixed, hand-written answers in place of the service and call nothing.
