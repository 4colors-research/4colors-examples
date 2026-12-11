# When a previous solution helps a new optimization search

**Read the post:** [When a previous solution helps a new optimization search](https://4colors-research.com/explore/qubo-warm-starts/?utm_source=github&utm_medium=examples&utm_campaign=qubo-warm-starts&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=qubo-warm-starts&utm_content=readme-top)

When a network-splitting problem changed, reusing its previous answer as the starting point of the new search left
a much smaller gap to the best known cut at a 1 s budget than a fresh search did. The code here re-scores
yesterday's answer on today's data, starts the search from it, puts the cost of change into the objective, and
compares a fresh and a warm search on one changed graph.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=qubo-warm-starts&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Re-score the old answer and start the search from it

Builds a four-vertex weighted Max-Cut, scores yesterday's cut on today's weights, and asks the service for the best
cut in 1 s starting from yesterday's cut. It prints the re-scored value, the returned value, the same value computed
from your own data, and how many vertices really moved (a mirrored cut counts as the same cut).

```bash
python rescore_warm_start.py
```

Expected output:

```text
10
10
10
0
```

### 2. Put the cost of change into the objective

Builds a four-asset selection that holds exactly two assets, with a cost per asset added or removed written into the
linear scores, and asks the service for the best pair in 1 s starting from yesterday's portfolio. It prints the
assets held, the objective net of trading cost, and whether the answer meets the "exactly two" row on your machine.

```bash
python rebalance_with_cost.py
```

Expected output:

```text
[0, 1]
14
True
```

### 3. Compare a fresh and a warm search on one change

Generates a 2,000-vertex weighted graph, redraws 1% of its weights, solves yesterday's model for 1 s, then runs a
fresh and a warm search on today's model with the same time limit and seed. It prints yesterday's answer re-scored,
both objectives, and how many vertices the warm search moved.

```bash
python warm_vs_fresh_round.py
```

Expected output:

```text
15468
15477
15479
7
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run every script end to end on fixed, hand-written answers and call nothing: they check the printed values,
that the Max-Cut objective equals the cut on all 16 assignments of the small graph, that the trading cost is charged
per change, that a broken portfolio is rejected, what each job was sent (warm start, seed, time limit), and the
no-answer branch. The older tests below run as well.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they follow a weighted Max-Cut over a week of
daily changes and compare warm and cold jobs.

### The model

A random 3-regular graph on n nodes (default 10,000) with integer edge weights 1..10, and the task is a weighted
Max-Cut: split the nodes in two so the cut edges weigh as much as possible. Each day, 5% of the edges get a new
weight. The graph stays the same, so yesterday's cut is still a valid cut today. `daily_maxcut.py` builds the days from
a seed; `examplekit.maxcut_qubo` writes Max-Cut as `min E(x)`, with `cut(x) = -E(x)`.

### Setup

```bash
pip install "fourcolors[optimizer]" matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

What Step 2 bills if you run it as shown: one 10 s day-0 job plus 6 days x 3 seeds x 2 arms x 3 s, at most
118 search-seconds.

### Step 1: the warm start in two lines

```python
import fourcolors.qubo

r0 = fourcolors.qubo.solve(model_today, time_limit_s=3, seed=1)                            # cold
r1 = fourcolors.qubo.solve(model_today, time_limit_s=3, seed=1, warm_start=yesterday)       # warm
```

`yesterday` is a list of 0/1 values in variable order (yesterday's `result.solution`), or a dict
`{label: value}`. Use the same seed and time limit for both, so the warm start is the only difference.

### Step 2: run the week

```bash
python warm_vs_cold.py --out runs/warm --n 10000 --days 6 --time-limit 3 --seeds 1 2 3
```

Day 0 is solved once, cold. On days 1 to 6, each seed runs a cold job and a warm job with the same time limit, and the
best cut of the day becomes tomorrow's warm start. Each day prints `day 3: best cut 78012 over 6 job(s)`.

The script also records a `carry_over` row per day: yesterday's answer scored on today's weights, before any search.

### Step 3: time to quality, from the trajectory

Every result carries `trajectory`: each improvement the search found, with the service's own search time
(`t_search_s`). Time to quality is read from it, so nothing is timed on your side:

```python
from examplekit import time_to_target
t = time_to_target(r1.trajectory, target=-best_cut)     # energy terms: E = -cut; None if never reached
```

Before comparing warm with cold, check what the first point of a warm job is:

```bash
python first_points.py runs/warm/results.jsonl
```

It reports whether the service lists the warm start itself as the first trajectory point (at t = 0), or whether the
first point is the first improvement on it. On our run: the warm start is listed at t = 0 on every
warm job (36 jobs). That decides how to read the chart: if the warm start is listed, a warm job "reaches" any quality its
starting answer already has at 0 s.

```bash
python plot.py runs/warm --out figures --quality 0 0.001 0.005
```

### Unit tests for these scripts

The tests check the daily model, check the script's plumbing on fixed answers (warm jobs send
yesterday's answer, cold jobs none), and check the first-point verdicts.
