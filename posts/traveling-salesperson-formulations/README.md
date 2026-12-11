# Model a traveling salesperson tour with exact rows

**Read the post:** [Model a traveling salesperson tour with exact rows](https://4colors-research.com/insights/traveling-salesperson-formulations/?utm_source=github&utm_medium=examples&utm_campaign=traveling-salesperson-formulations&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=traveling-salesperson-formulations&utm_content=readme-top)

A traveling salesperson tour is a permutation, not a collection of short edges. Keep visit rules exact and score the decoded route on original distances. The scripts here build a four-city tour in the position model, once with the visit rules as exact rows and once with penalties, decode the route from the returned bits and recompute its length on the original distances.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=traveling-salesperson-formulations&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. The visit rules as exact rows

Builds the four-city position model with one exact row per city and per position, and asks the service for a 1 s search. It decodes the tour, recomputes its length with the closing arc, and prints beside it the shortest tour length, found by enumeration.

```bash
python tsp_exact_rows.py
```

Expected output:

```text
{'m': 8, 'feasible': True, 'rows_checked': 8, 'rows_violated': 0}
True [3, 0, 1, 2]
13 13
13
```

### 2. The same tour with penalties

Sends the same tour with the visit rules as squared penalties and no rows, in a 1 s search. It rejects any answer that breaks a visit rule, then decodes the tour and prints its length beside the energy.

```bash
python tsp_penalties.py
```

Expected output:

```text
[3, 0, 1, 2]
13 13
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts with the service replaced by fixed, hand-written tours and call nothing: they check the decoded tour, that its length equals the energy, the enumeration, that a broken assignment is rejected, and the no-answer branch.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they sweep random instances of several sizes with exact rows and with penalties at several weights, and compare each tour with the exact optimum where it can be computed.

### What you will learn

- The textbook TSP QUBO: one 0/1 variable per (city, position), and why its size grows as n^3.
- How to write "each city once" and "each position once" as exact rows instead of penalty terms, and what that does
  (every constrained answer is checked) and does not fix (the size, and the landscape).
- How to decode an answer back to a tour and check it in plain Python, with the exact optimum for small n.
- When a QUBO is the right home for routing, and when a routing tool is.

### Setup

1. Install the client and point it at the key:

```bash
pip install "fourcolors[optimizer]" numpy matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

### Step 1: the encoding

`x[i*n + p] = 1` when city i is visited at position p. Stack the variables as an n x n matrix: a tour is a
permutation matrix, one 1 in every row (each city once) and every column (each position once).

The tour length is the sum of `d[i][j] * x[i,p] * x[j,p+1]` over every position p and every ordered pair of
different cities i, j (position n wraps to 0). That is n^2 (n - 1) quadratic terms: each of the n(n - 1)/2
distances appears 2n times, once per position and direction.

The 2n "exactly one" rules go in one of two ways:

- `tsp.exact_model(d)`: 2n exact rows, `m.add_constraint({...: 1}, lo=1, hi=1)`. The service checks every
  constrained answer against them.
- `tsp.penalty_model(d, lam)`: `lam * (sum - 1)^2` per row and column, the textbook form. It adds another
  n^2 (n - 1) quadratic terms, and a weight lam you have to choose.

| Cities n | Distances (routing input) | QUBO variables | Quadratic terms, exact rows | Quadratic terms, penalties |
|---|---|---|---|---|
| 10 | 45 | 100 | 900 | 1,800 |
| 30 | 435 | 900 | 26,100 | 52,200 |
| 100 | 4,950 | 10,000 | 990,000 | 1,980,000 |
| 1,000 | 499,500 | 1,000,000 | about 10^9 | about 2 x 10^9 |

These come from the formula (`tsp.model_size`), which the tests check against the built model.

### Step 2: the sweep

```bash
python solve_tsp.py --out runs/tsp --sizes 5 6 8 10 12 15 20 30 --time-limit 5 --seeds 1 2 3
python plot.py runs/tsp --out figures
```

One random instance per size. Encodings: exact rows, and penalties at lam = 0.5, 1, 2 and 5 times the longest
distance. Each returned answer is decoded; one that is not a permutation counts as "not a tour". Up to n = 12 the script also
computes the exact optimum with Held-Karp and records each tour's distance from it; above 12 it records none.

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check Held-Karp against brute force, the size formula against the built model, that a tour's energy equals
its length in both encodings, that the exact rows admit permutations only, that decoding rejects non-permutations, and
run the script's plumbing (rows, figures) on fixed canned answers.
