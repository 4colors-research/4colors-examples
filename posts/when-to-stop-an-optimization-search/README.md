# When should you stop an optimization search?

**Read the post:** [When should you stop an optimization search?](https://4colors-research.com/insights/when-to-stop-an-optimization-search/?utm_source=github&utm_medium=examples&utm_campaign=when-to-stop-an-optimization-search&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=when-to-stop-an-optimization-search&utm_content=readme-top)

A usable incumbent can arrive before search ends. Set the stopping rule and fallback in advance, using the objective and deadline that matter. The code here stops a job once its best answer meets a target, stops it at a deadline with a fallback plan, and replays a patience rule on the improvement record of finished jobs.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=when-to-stop-an-optimization-search&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Stop at a target

Submits a two-variable model with a 10 s time limit, reads each new best answer as it arrives, and stops the job once the energy meets the target. It then recomputes the energy of the answer on your machine and prints the seconds billed.

```bash
python stop_at_target.py
```

Expected output:

```text
running -1
stopped
-1
True
0.16
```

### 2. Stop at a deadline, with a fallback

Submits the same model with a 30 s time limit, waits at most 10 s on your clock, and stops the job if it is still running. If no answer came back, it keeps the plan already in use.

```bash
python stop_at_deadline.py
```

Expected output:

```text
stopped
[0, 1]
10.01
```

### 3. Test a patience rule before you deploy it

Solves three 1,000-spin glass models on a 10 x 10 x 10 lattice for 10 s each and replays a 2 s patience rule on each job's improvement record: where the rule would have stopped and the best energy at that point, next to the best energy at the full budget.

```bash
python replay_patience.py
```

Expected output:

```text
0 finished
2.521563
-1782 -1782
1 finished
2.521702
-1778 -1778
2 finished
2.521653
-1790 -1790
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs the three scripts end to end: the target reached and not reached, the deadline reached (a job that is still running when the wait ends) and not reached, the fallback when no answer comes back, the lattice model's size and couplings, and the patience replay on a hand-written improvement record. The tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they watch a large Max-Cut job stream its improvements and stop it with a no-progress rule.

### Setup

Install the client and point it at the key:

```bash
pip install "fourcolors[optimizer]" matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

The model is Max-Cut on a random 3-regular graph with 100,000 nodes (`maxcut_model.py`), big enough that
improvements keep arriving for a while. Max-Cut asks for a split of the nodes into two sides that cuts as many edges
as possible; written as a QUBO, the energy is minus the cut.

What this post bills if you run every command: at most 60 s for Step 1 and at most 4 x 60 s for Step 2, so under
5 search-minutes, and less because the patience jobs stop early.

### Step 1: watch it work

`fourcolors.qubo.submit` returns a running job at once; the search goes on while your code runs.
`job.incumbents()` yields each better answer as it is found and then the final result, always last.

```python
import fourcolors.qubo

job = fourcolors.qubo.submit(model, time_limit_s=60, seed=1)
for best in job.incumbents():
    print(best.status, best.objective)      # "running" for each new best, then the final result
print(best.billed_s)                        # the final result's billed search seconds
```

```bash
python watch.py --out runs/watch --n 100000 --time-limit 60
python watch.py --out runs/watch --n 100000 --time-limit 60 --live-plot      # a window that redraws
```

### Step 2: a no-progress stop rule

`job.best()` peeks at the best answer so far without waiting (None until the first one); `job.stop()` stops the
job and returns the best answer it had. The rule below stops once the cut has not improved for `patience` seconds:

```python
best_energy, last_gain = None, time.monotonic()
while True:
    b = job.best()                                   # None until the first answer
    if b is not None and b.status != "running":      # the job ended by itself
        result = b; break
    if b is not None and (best_energy is None or b.objective < best_energy):
        best_energy, last_gain = b.objective, time.monotonic()
    if best_energy is not None and time.monotonic() - last_gain >= patience:
        result = job.stop(); break                   # keeps the best so far
    time.sleep(1)
```

```bash
python stop_rule.py --out runs/stop5  --n 100000 --time-limit 60 --patience 5  --seeds 1 2
python stop_rule.py --out runs/stop15 --n 100000 --time-limit 60 --patience 15 --seeds 1 2
```

#### Pick the patience from the record, not a guess

A trajectory only gets a point when the service reports an improvement, so the gaps between points set a floor on a
sensible patience. Read them from your own run:

```bash
python cadence.py runs/watch/results.jsonl
```

### Step 3: plot

```bash
python plot.py runs/watch runs/stop5 runs/stop15 --out figures
```

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests drive the stop rule with a fake clock and a job that holds one fixed answer: it stops exactly `patience`
seconds after the last gain, returns a job that ended by itself as it is, and keeps the best on Ctrl-C. They also check the
cadence summary.
