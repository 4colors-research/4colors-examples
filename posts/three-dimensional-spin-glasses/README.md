# More jobs or more seconds? Spending a search budget on a 3D spin glass

**Read the post:** [More jobs or more seconds? Spending a search budget on a 3D spin glass](https://4colors-research.com/insights/three-dimensional-spin-glasses/?utm_source=github&utm_medium=examples&utm_campaign=three-dimensional-spin-glasses&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=three-dimensional-spin-glasses&utm_content=readme-top)

On an 8,000-spin glass, the spread across repeated jobs can outweigh the median gain from a longer search. Compare both on the same disorder sample. The scripts here build Edwards-Anderson lattices with ±1 couplings, run repeated jobs with different seeds on one disorder sample, read a job's published improvements, and upload a million-spin lattice once to solve it by its id.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=three-dimensional-spin-glasses&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Run several jobs on one disorder sample, and read what a running job reports

Builds the 20 × 20 × 20 lattice of disorder sample 1, runs five independent 1 s jobs and rescores each answer from the couplings, then runs one 3 s job and prints its trajectory, energy per spin, and billed seconds. This script holds two consecutive post blocks (marked `# --- post block <k> ---`), because the second uses the lattice the first builds.

```bash
python repeated_jobs.py
```

Expected output:

```text
1 -13746 True
2 -13738 True
3 -13712 True
4 -13734 True
5 -13758 True
-13758
0.018333 -1.3395
0.521385 -1.7145
1.265201 -1.71575
2.37025 -1.71675
3.013843 -1.7185
True
3.0
```

### 2. Scaling up to a million spins

Builds the periodic side-100 lattice (1,000,000 spins, 3,000,000 couplings), uploads it once and runs three 10 s jobs by its id. It rescores every answer and prints the energy per spin. Building the model takes a few seconds and about 1 GB of memory.

```bash
python million_spins.py
```

Expected output:

```text
4cb833f44fab7ec64a2b69fda0ba7de456f2bdd963eacb3c3ee6f00de52d3844
1 -1.762054 True
2 -1.762598 True
3 -1.762806 True
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts with the service replaced by fixed, hand-written spin assignments and call nothing: they check the model sizes, the calls each script makes, that the script's own rescoring agrees with a correct reported energy and catches a wrong one, and the no-answer branch.
