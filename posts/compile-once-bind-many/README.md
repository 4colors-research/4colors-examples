# Compile a parameterized quantum circuit once or bind first?

**Read the post:** [Compile a parameterized quantum circuit once or bind first?](https://4colors-research.com/explore/compile-once-bind-many/?utm_source=github&utm_medium=examples&utm_campaign=compile-once-bind-many&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=compile-once-bind-many&utm_content=readme-top)

Reuse one parameterized compile across evaluations, or bind first when particular angles simplify the circuit. Compare the cost of both workflows. The code here compiles a two-layer QAOA Max-Cut circuit once with its parameters kept, binds it to a point, then binds first and compiles at special angles and at three trajectory points, recounting the two-qubit gates of every returned circuit.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=compile-once-bind-many&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]" networkx
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Compile once and bind many, then bind first

Steps three and five continue from step two, so the three post blocks are in one script, in post order. It compiles the 16-qubit circuit once for a bundled heavy-hex design with a 10 s budget and binds your own `Parameter` objects to one point; then it compiles the circuit bound to special angles (cost angles pi, mixer angles zero) and at three random points, each with a 1 s budget, and prints each count next to the symbolic one.

```bash
python compile_once_bind_first.py
```

Expected output:

```text
['b0', 'b1', 'g0', 'g1']
189
189
0
0
0
3
189
173
189
147
1
174
189
147
2
181
189
151
3
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end and checks the five compiles it requests (budgets and circuit size), the printed counts and recounts, that binding by object gives each layer its own angles, and the no-circuit branch. The tests feed fixed, hand-written answers (the input circuit back, unchanged, with a fixed depth) and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they compile ansatze of up to 480 parameters through the Qiskit plugin and run a small optimization loop four ways.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[qiskit]" qiskit-aer qiskit-ibm-runtime qiskit-qasm3-import scipy matplotlib pyyaml
export FOURCOLORS_KEY_FILE=/path/to/key-file   # the key is read from the file, in the process
```

The scripts also import `../../shared/examplekit.py` and the shared QAOA code in `../../shared/qaoakit/` (ansatze, the
equivalence check, both compilers at a matched budget).

#### Step 1: compile once, through the Qiskit plugin

```python
from qiskit.circuit import ParameterVector
from qiskit_ibm_runtime.fake_provider import FakeFez
from fourcolors.quantum import compiler

pm = compiler.generate_pass_manager(FakeFez(), time_budget_s=30, seed=1,      # the job's target: FakeFez's own
                                    approximation_mode="exact")              # description and calibration
out = pm.run(ansatz)
record = pm.property_set["fourcolors_result"]                                 # job, billed_s, verification
```

Or without the plugin: `res = compiler.compile(ansatz, targets.from_qiskit(FakeFez()), time_budget_s=30, seed=1,
approximation_mode="exact")` (`from fourcolors.quantum import targets`), then `out = res.to_qiskit()`. A target is a
description of the device, never a name. `time_budget_s` is the one knob: the service returns the best circuit it
found by then; with no budget it returns its instant answer. `res.parameters` lists the names to bind, in your
circuit's order. (The post's runs give both 4colors routes the same map, the device's 169 working couplers as a
description: `ak.device_target()`. Qiskit gets FakeFez's published target: `ak.qiskit_target()`.)

#### Step 2: bind many times

```python
for values in steps:                                   # values: one float per parameter
    bound = out.assign_parameters(dict(zip(ansatz.parameters, values)))   # by your own Parameter objects
    # or by position: out.assign_parameters(values), in ansatz.parameters order
```

#### Step 3: an OpenQASM text input is bound by name

A circuit sent as OpenQASM text comes back with new parameters, and Qiskit sorts them by name (`t0, t1, t10, t11,
t2, ...`). Bind them by name:

```python
out = compiler.compile(qasm3_text, targets.from_qiskit(FakeFez()), time_budget_s=30).to_qiskit()
bound = out.assign_parameters({p: values_by_name[p.name] for p in out.parameters})
```

Keep the result of `compile()`: the service does not keep your parameter names.

> **Three ways to bind wrong**
>
> 1. **New objects for the same circuit.** A new `ParameterVector` has new identities, even with the same names.
>    Bind with the `Parameter` objects of the circuit you compiled, or by position on a Qiskit input's result.
> 2. **Position after a text round trip.** OpenQASM text in means parameters out sorted by name (`t10` before
>    `t2`). Bind by name.
> 3. **A nonlinear expression.** `a**2` becomes one more generated name in the circuit text (`res.circuit`), so a
>    positional bind from the text alone raises a length error. `to_qiskit()` on the result still gives your `a`.

#### Step 4: the loop

A COBYLA loop on the Aer estimator (noiseless, exact expectation) for QAOA p = 2 on a 12-node 3-regular graph, four
ways: compiled once by 4colors, compiled once by Qiskit, compiled at every step by 4colors, and compiled at every
step by Qiskit. Equivalent circuits give the same energies, so every arm walks the same path; only the compile cost
differs. The compile-once arms run 60 evaluations; the compile-per-step arms stop at 20 (`--per-step-evals 20`),
because compiling at every step is the pattern this post argues against, so their final ratios are lower for that
reason alone.

#### Run it

```bash
python run.py --out runs/p1         # defaults: 8 ansatze, 2-480 parameters, budget 30 s, seed 1
python plot.py --out runs/p1        # gates.png, compile_cost.png, loop.png, table.md
```

`results.jsonl` rows (`kind`): `compile` (one per ansatz and route: two-qubit gates, depth, parameter count,
verification label, job id, billed seconds, refusal code), `bindings` (gate count per binding, binding time, checks),
`text_demo`, `loop` (evaluations, compile seconds, billed seconds, energy trace, final ratio against the brute-force
maximum cut).

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check that the binding check accounts for routing (a routed circuit passes, a wrong binding fails), that
parameters survive both routes, that the selection rule charts only strict wins per panel, and check the script's
plumbing on fixed circuits: every route including the instant comparison, the text demo (by name passes, by
position fails at 12 parameters) and the four loop arms walking the same path.
