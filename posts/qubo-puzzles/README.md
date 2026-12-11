# Model N-queens, Sudoku and map coloring with exact constraints

**Read the post:** [Model N-queens, Sudoku and map coloring with exact constraints](https://4colors-research.com/explore/qubo-puzzles/?utm_source=github&utm_medium=examples&utm_campaign=qubo-puzzles&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=qubo-puzzles&utm_content=readme-top)

Model N-queens, Sudoku and map coloring in Python with exact constraints, then decode each answer and check it with
independent code. Each script here builds one puzzle as a model with exact rows, asks the service for an answer,
decodes it into a board, a grid or a map, and checks it with code that does not read the model.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=qubo-puzzles&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. N-queens: solve the model and check the board

Builds the eight-queens model (64 variables, a zero objective, one exact row per board row and column, an
at-most-one row per diagonal) and asks the service for an answer in 1 s. It prints the service's row check, the
queens' coordinates, and whether they pass an independent check on board coordinates.

```bash
python n_queens.py
```

Expected output:

```text
finished
{'m': 46, 'feasible': True, 'rows_checked': 46, 'rows_violated': 0}
[(0, 1), (1, 3), (2, 5), (3, 7), (4, 2), (5, 0), (6, 6), (7, 4)]
True
```

### 2. Sudoku: eliminate impossible choices first

Drops every digit the clues already rule out, makes each remaining group of choices an exactly-one row, and asks the
service for an answer in 5 s. It prints the model size, the completed grid, and whether every row, column and box
holds the digits 1 to 9.

```bash
python sudoku.py
```

Expected output:

```text
153 204
finished
534678912
672195348
198342567
859761423
426853791
713924856
961537284
287419635
345286179
True
```

### 3. Map coloring: forbid conflicts or minimize them

Colors the 48 contiguous US states and DC three times, with up to 5 s each: four colors with conflicts forbidden by
rows, three colors with clashing borders counted in the objective, and three colors with conflicts forbidden. Each
line is the job status and the clashes counted on the border list, or the reason no answer came back.

```bash
python map_coloring.py
```

Expected output:

```text
('finished', 0)
('finished', 2)
('finished', 'no_feasible_found')
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run each script end to end and check the model sizes, that a valid board, grid or coloring is accepted, that
a broken one is rejected, and the no-answer branch. They feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they solve all three puzzles over several
seeds, record every answer, and draw pictures. They also need matplotlib:

```bash
pip install "fourcolors[optimizer]" matplotlib
```

### What you will learn

- The one-hot pattern: a 0/1 variable for each (thing, choice), and "pick exactly one" as an exact row.
- How to write a model that is all rows and no objective (Sudoku, N-queens), and one that mixes both (map coloring:
  exact one-color rows, conflicts in the objective).
- How to decode the 0/1 answer back into a grid, a board or a map, and verify it in plain Python.
- What the service says when a puzzle has no answer at all (`reason["code"] == "no_feasible_found"`).

### Step 1: N-queens in a dozen lines

```python
import fourcolors.qubo

n = 8
m = fourcolors.qubo.to_model({}, [0] * (n * n), n=n * n)       # no objective
for r in range(n):
    m.add_constraint({r * n + c: 1 for c in range(n)}, lo=1, hi=1)      # one queen per row
for c in range(n):
    m.add_constraint({r * n + c: 1 for r in range(n)}, lo=1, hi=1)      # one per column
# ... and at most one per diagonal: m.add_constraint({...: 1}, hi=1)   (see puzzles.nqueens_model)

r = fourcolors.qubo.solve(m, time_limit_s=1, seed=1)
# 1 s is enough to try it. Each search runs to its time limit and is billed for it.
queens = [(i, j) for i in range(n) for j in range(n) if r.solution[i * n + j]]
```

An objective of all zeros is allowed: the model is pure rows, and any answer that meets them all is a solution.

### Step 2: solve all three

```bash
python solve_puzzles.py --out runs/puzzles --time-limit 5 --seeds 1 2 3
```

Each answer is decoded and checked in plain Python (`puzzles.sudoku_valid`, `puzzles.nqueens_valid`,
`puzzles.coloring_conflicts`), and beside that the script stores the client's check (`m.feasible`) and the service's
(`r.constraints`). Every constrained answer is checked by the service against its rows; the script checks it a second
and third time. Lines read like:

```
sudoku eliminated seed=1 valid=True
32-queens seed=1 valid=True
US map k=3 conflicts_in_objective seed=1 conflicts=2 reason=None
US map k=3 all_exact              seed=1 conflicts=None reason=no_feasible_found
```

The script also writes reference rows: the Sudoku solved by plain backtracking, and the fewest conflicts possible on
the US map with k colors, found by an exact branch and bound in plain Python (2 with 3 colors, 0 with 4).

### Step 3: pictures

```bash
python plot.py runs/puzzles --out figures
```

This writes `usmap_k3.png` and `usmap_k4.png` (conflicting borders drawn thick), `nqueens_8.png`, `nqueens_16.png`,
`nqueens_32.png` and `sudoku.png`.

### Unit tests of the earlier scripts

The tests check that the rows admit exactly the known solutions on small cases (4-queens has 2, 5-queens has 10; a
small 4x4 Sudoku has one), that the coloring objective counts conflicts on every assignment of a small graph, and run
the script's plumbing (rows, checks, plots) on fixed hand-made answers, and the smoke-check command.
