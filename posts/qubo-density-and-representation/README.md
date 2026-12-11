# When QUBO density matters more than variable count

**Read the post:** [When QUBO density matters more than variable count](https://4colors-research.com/insights/qubo-density-and-representation/?utm_source=github&utm_medium=examples&utm_campaign=qubo-density-and-representation&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=qubo-density-and-representation&utm_content=readme-top)

Two models with 100,000 variables can have 150,000 or 12.8 million couplings. Count interactions before choosing a representation. The scripts here build a ring model with a chosen degree, a fully dense MIMO detection model and one small assignment problem written with penalties and with exact rows, solve each with the service, and recheck every answer on the original model; a fourth script shows locally how scaling and rounding can change a model.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=qubo-density-and-representation&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Build a model with a controlled degree

Builds a ring of 100 variables, each joined to its 16 nearest neighbors, and asks the service for a 1 s search. It prints the coupling count, the job status, the energy and the same energy recomputed from the returned answer.

```bash
python ring_degree.py
```

Expected output:

```text
800
finished
-268
100
-268.0
```

### 2. A dense model where the density is real

Builds maximum-likelihood detection for a 16 × 16 channel as a fully dense ±1 model and solves it for 1 s. It compares the detected symbols with the ones that were sent: bit errors, and whether the answer fits the received signal at least as well.

```bash
python mimo_detection.py
```

Expected output:

```text
120
0
True
```

### 3. Tell real density from encoding density

Writes four tasks in three slots twice, once with a penalty for each "one slot per task" rule and once with exact rows, and solves each for 1 s. It prints the couplings each version stores and checks each answer on the exact model.

```bash
python penalty_vs_exact_rows.py
```

Expected output:

```text
penalty 30
penalty 7
True
7
exact rows 18
exact rows 7
True
7
```

### 4. Change the representation, then score on the original

Scores the four states of a two-variable model before and after rounding, and after halving then rounding. It runs locally and calls nothing.

```bash
python rounding_check.py
```

Expected output:

```text
[(1, 0)]
[(1, 0)]
[(1, 0), (1, 1)]
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run each script with the service replaced by fixed, hand-written answers and call nothing: they check the coupling counts, that the recomputed energies match, that the checks accept a valid answer and flag a broken one, and the no-answer branch.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they generate random regular and fully dense models at up to 100,000 variables, upload each once and solve it at several time limits.

### What you will learn

- How to generate a large dense model in slices and write it straight to a compressed file the API takes
  (`dense.write_file`), without holding a second copy in memory.
- How to check, before a sweep, that a model this size is admitted on your plan: one recorded admission probe.
- How to upload once and solve by `input_id` at many budgets, so each extra budget costs no upload.
- How to re-score each returned answer yourself (`dense.energy`), and why the gap is measured to the best answer any solver
  found, not to a proven optimum.

### The models

| Family | Variables | Terms per variable | Couplings | What it stands for |
|---|---|---|---|---|
| random regular, +-1 couplings (Max-Cut form) | 100,000 | 4, 16, 64, 256 | 0.2M, 0.8M, 3.2M, 12.8M | sparse to dense graph models at a fixed size |
| fully dense, integer weights in [-100, 100] | 3,000, 5,000, 7,000 | n - 1 | 4.5M, 12.5M, 24.5M | a model where every pair interacts |

Each size has three fresh generator seeds. `dense.reg_instance` builds a degree-d graph as d random perfect
matchings (repeated pairs merged, so a few nodes end up just below d); `dense.full_instance` fills the upper
triangle block by block. Both are pure functions of the size and seed, and every row records the instance's sha256.

### Setup

1. Install the client and point it at the key:

```bash
pip install "fourcolors[optimizer]" numpy zstandard matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

### Step 1: size it before you build it

```bash
python run.py --out runs/plan --family reg --plan-only
```

```
  reg n=100000 degree=4: 200,000 couplings (400,000 matrix entries), 0.00 GB raw
  ...
  reg n=100000 degree=256: 12,800,000 couplings (25,600,000 matrix entries), 0.21 GB raw
```

### Step 2: one admission probe

```bash
python run.py --out runs/probe --family reg --degrees 256 --instance-seeds 101 --probe
```

### Step 3: upload once, solve at every budget

```python
import fourcolors.qubo
import dense

inst = dense.reg_instance(100_000, 256, seed=101)
dense.write_file(inst, "reg256.4cqb.zst")                       # streamed in slices, one zstd frame
input_id = fourcolors.qubo.upload("reg256.4cqb.zst")
for T in (1, 3, 10, 60, 300):
    r = fourcolors.qubo.solve(input_id=input_id, time_limit_s=T, seed=1)
    print(T, dense.energy(inst, r.solution), r.objective)       # our number beside the service's
```

`run.py` does this for every family, degree, instance and seed, records the first-answer time and the trajectory,
and checks that the service's objective equals the local re-score on each returned answer (`agrees`).

### Step 4: tables and pictures

```bash
python plot.py runs/dense/results.jsonl runs/dense-rivals/results.jsonl --out figures
```

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check both generators (sorted, no repeats, weights in range, deterministic by seed, blocks independent),
that the energy equals a plain-Python loop on each returned answer of small models, that the compressed file round-trips
through the client's reader with the same energy, the selection rule on hand-made rows (wins kept; ties, overruns
and missing answers left out), and run the scripts' plumbing on fixed canned answers.
