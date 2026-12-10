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

### 1. Run several jobs on one disorder sample, and read what a running job reports

Builds the 20 × 20 × 20 lattice of disorder sample 1, runs five independent 1 s jobs and rescores each answer from the couplings, then runs one 3 s job and prints its trajectory, energy per spin, and billed seconds. This script holds two consecutive post blocks (marked `# --- post block <k> ---`), because the second uses the lattice the first builds.

```bash
python repeated_jobs.py
```

Expected output:

<!-- live-output: repeated_jobs.py -->

### 2. Scaling up to a million spins

Builds the periodic side-100 lattice (1,000,000 spins, 3,000,000 couplings), uploads it once and runs three 10 s jobs by its id. It rescores every answer and prints the energy per spin. Building the model takes a few seconds and about 1 GB of memory.

```bash
python million_spins.py
```

Expected output:

<!-- live-output: million_spins.py -->

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts with the service replaced by fixed, hand-written spin assignments and call nothing: they check the model sizes, the calls each script makes, that the script's own rescoring agrees with a correct reported energy and catches a wrong one, and the no-answer branch.
