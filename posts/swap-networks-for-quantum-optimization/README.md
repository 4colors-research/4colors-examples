# Swap networks: plan the interaction order before routing

**Read the post:** [Swap networks: plan the interaction order before routing](https://4colors-research.com/insights/swap-networks-for-quantum-optimization/?utm_source=github&utm_medium=examples&utm_campaign=swap-networks-for-quantum-optimization&utm_content=readme-top) · **Docs:** [4colors Quantum Compiler](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=swap-networks-for-quantum-optimization&utm_content=readme-top)

When many qubit pairs must meet on sparse hardware, choose the interaction order before routing. Compare
full-graph and structured constructions fairly. The scripts here build a five-qubit all-pairs cost layer as plain
rotations and as line swap networks, check locally that each is the operation it should be, compile them with the
4colors Quantum Compiler, and measure what dropping an edge the device cannot couple costs in the objective.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=swap-networks-for-quantum-optimization&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[qiskit]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. The logical layer and a restoring swap network

Builds the layer twice, as plain rotations and as a line swap network that restores the original order, checks that
every pair met and that both are the same operation, then compiles each for a bundled 156-qubit heavy-hex design
with a 10 s budget and prints two-qubit gates, two-qubit depth and the verification label.

```bash
python restoring_swap_network.py
```

Expected output:

```text
True
True
direct 24
direct 19
direct pending
swap network 24
swap network 19
swap network pending
```

### 2. Leave the order reversed

Drops the restoring swaps, checks that the network equals the logical layer followed by a reversal of the line,
compiles it with the same target and budget, and prints its two-qubit gates, final layout and verification label.

```bash
python reversed_swap_network.py
```

Expected output:

```text
[4, 3, 2, 1, 0]
True
24
[47, 37, 45, 46, 44]
pending
```

### 3. Measure what dropping an edge costs

On a four-variable Max-Cut instance, records the removed weight, scores the device-native surrogate's best answer
on the full objective against the full optimum (checking all 16 assignments), then compiles both cost layers for
the same target and budget and prints their two-qubit gates and depth.

```bash
python dropped_edge_cost.py
```

Expected output:

```text
5 7 3
True
full graph 9
full graph 9
native subgraph 6
native subgraph 4
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the three scripts end to end: the local checks as printed (pairs met, operator
equivalence, the Max-Cut bound), the gate counts of the circuits they build, the budget of every compile, what they
print, and the branch for a job that ends without a circuit. The tests feed fixed, hand-written answers and call
nothing.
