# D-Wave's published knapsack benchmark compared with a classical QUBO solver

**Read the post:** [D-Wave's published knapsack benchmark compared with a classical QUBO solver](https://4colors-research.com/insights/published-qubo-showcases/?utm_source=github&utm_medium=examples&utm_campaign=published-qubo-showcases&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=published-qubo-showcases&utm_content=readme-top)

The post compares the knapsack results that a published study reported for D-Wave's hybrid solvers with short jobs on the 4colors Optimizer for QUBO, on the same instance files and against each file's proven optimum. The code here solves each of the ten files once, with the capacity as one exact row, and checks the chosen items' weight and value against the file and the optimum.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=published-qubo-showcases&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Solve the ten knapsack files and check each answer

Download the ten files named in the script (`s200_2.kp` to `s2000_2.kp`) from the authors' dataset (Mendeley Data, fbj4ycdn98) into this folder first; they are not included here. For each file the script builds a model with the item values as a linear objective to maximize and the capacity as one row, solves it for 1 s (4 s at 2,000 items), recomputes the chosen items' value and weight from the file, and prints the gap to the optimum.

```bash
python run.py
```

Expected output:

```text
s200_2 finished
65253 65253
True
0.0
s200_3 finished
606929 606929
True
0.0
s500_1 finished
163054 163054
True
0.0
s500_2 finished
155718 155718
True
0.0
s500_3 finished
1586838 1586838
True
0.0
s1000_1 finished
3195539 3195539
True
0.0
s1000_2 finished
313797 313797
True
0.0
s1000_3 finished
3141393 3141393
True
0.0
s2000_1 finished
638952 638952
True
0.0
s2000_2 finished
638347 638347
True
0.0
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the script end to end on small hand-written `.kp` files in a temporary folder: it checks the model sent for each file (one variable per item, one capacity row, the 1 s and 4 s time limits), that the weight check accepts a hand-written answer that fits and rejects one that does not, and the no-answer branch. The tests feed fixed, hand-written answers and call nothing.
