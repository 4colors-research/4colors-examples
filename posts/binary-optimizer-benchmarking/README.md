# How to benchmark binary optimizers on the original objective

**Read the post:** [How to benchmark binary optimizers on the original objective](https://4colors-research.com/explore/binary-optimizer-benchmarking/?utm_source=github&utm_medium=examples&utm_campaign=binary-optimizer-benchmarking&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=binary-optimizer-benchmarking&utm_content=readme-top)

Benchmark binary optimizers with a common scorer, declared repeated runs, checked constraints and measured time. Label each reference and its proof status. The scripts here solve a toroidal Max-Cut instance in three declared repeated jobs and score every answer with their own scorer, keeping failed jobs apart, and set up balanced Max-Cut with the balance rule as an exact row and as a penalty.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=binary-optimizer-benchmarking&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Build the model and score it yourself

Builds a 100 × 100 toroidal grid with ±1 weights, solves it as an Ising model in three 10 s jobs with seeds 1 to 3, and scores each answer from the original weights. It prints each cut, the median and range, and any failed jobs apart.

```bash
python toroidal_maxcut.py
```

Expected output:

```text
1 6960 True
2 6960 True
3 6956 True
6960 6956 6960
[]
```

### 2. Hold the model fixed when you compare formulations

Builds balanced Max-Cut on a 1,024-node torus twice, with the balance rule as one exact row and as a penalty, and runs three 1 s jobs for each. It prints the cut of every answer, computed from the bits, and whether the answer is balanced.

```bash
python balanced_maxcut.py
```

Expected output:

```text
exact row 1 668 True
exact row 2 670 True
exact row 3 668 True
penalty 1 668 True
penalty 2 670 True
penalty 3 668 True
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts with the service replaced by fixed, hand-written answers and call nothing: they check the scorer against the reported energy, that a failed job and an empty answer are reported apart from the cuts, that an unbalanced answer is flagged, and the model sizes of both versions.
