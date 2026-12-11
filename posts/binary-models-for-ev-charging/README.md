# Schedule EV charging under a site power cap with exact rows

**Read the post:** [Schedule EV charging under a site power cap with exact rows](https://4colors-research.com/insights/binary-models-for-ev-charging/?utm_source=github&utm_medium=examples&utm_campaign=binary-models-for-ev-charging&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=binary-models-for-ev-charging&utm_content=readme-top)

Schedule charging sessions under vehicle, connector and site power limits. Measure the energy or service delivered, not just the number of cars served. The code here builds a small site with three vehicles, two connectors and a 6 kW cap, states the vehicle, connector and power rules as exact rows, asks the service for the most valuable schedule, and checks the answer slot by slot from the original data.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=binary-models-for-ev-charging&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Build and check a small site

Turns four candidate charging sessions into binary variables with their values in the objective, adds one row per vehicle, a site power row per slot and connector rows, and asks the service for the most valuable schedule. It then rebuilds the power trace from the chosen sessions and checks the cap, the one-session-per-vehicle rule and the connector rule.

```bash
python small_site.py
```

Expected output:

```text
finished
[('A', 'C1'), ('C', 'C1')]
14
[4, 4, 4]
True
True
{'m': 6, 'feasible': True, 'rows_checked': 6, 'rows_violated': 0}
```

### 2. Choose the operating objective: vehicles that must charge

Plans the same site twice with a lower bound on the vehicle rows: once with vehicle B required, once with all three required. It checks from the schedule that the required vehicles are served, and reports `no_feasible_found` when no schedule fits.

```bash
python must_charge.py
```

Expected output:

```text
('finished', [('A', 'C2'), ('B', 'C2')], 13, True)
('finished', 'no_feasible_found')
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run both scripts end to end and check the rows each one builds, that the checks accept a hand-written valid schedule and reject a hand-written broken one, the must-charge row, and the no-answer branch. They feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they model larger depots as a maximum-weight independent set with exact rows, from about 100 to 100,000 candidate tasks.

### The model: tasks, clashes and two kinds of rows

A **task** is one way to serve one vehicle: (vehicle, charger, start slot), running for the slots the vehicle
needs, inside its arrival-departure window. Two tasks clash when they

1. serve the same vehicle (a vehicle charges once), or
2. use the same charger in an overlapping slot.

Pick clash-free tasks that maximize delivered value (priority x energy): that is maximum-weight independent set
(MWIS) on the clash graph. A QUBO solver without rows needs it as a penalty, `-sum w x + P sum_edges x_u x_v`, with
P larger than any task's value. With exact rows the clashes are stated directly, and more compactly:

```python
import charging

inst = charging.for_tasks(1000, seed=1)            # a synthetic depot with about 1,000 candidate tasks
m = charging.model(inst)                           # maximize value; rows below
# one row per vehicle:            sum of its tasks          <= 1
# one row per (charger, slot):    sum of tasks using it     <= 1
print(len(inst.tasks), m.m, len(charging.conflict_edges(inst)))   # tasks, rows, the clash graph's edges
```

Every pairwise clash lies inside one of those groups, so the group rows say exactly what the edges say: the tests
check that the two forms admit the same schedules, on every assignment of a small depot. And a constraint that is
not a clash at all, a **site power cap** ("the chargers running in any slot may draw at most 60 kW"), is one more row
per slot (`site_kw=60`); on a pure independent-set encoding it has no natural place.

### Step by step

#### Setup

Install the client and point it at the key:

```bash
pip install fourcolors scipy matplotlib pyyaml pytest
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

Run the scripts from this directory (they import `../../shared/examplekit.py`).

#### Step 1: solve, decode, check

```python
import fourcolors.qubo

r = fourcolors.qubo.solve(m, time_limit_s=1, seed=1)
schedule = charging.decode(inst, r.solution)       # [(vehicle, charger, start), ...]
print(charging.check(inst, schedule))              # {"valid": True, "value": ..., "served": ..., ...}
print(m.feasible(r.solution), r.constraints["feasible"])   # the client's row check and the service's
```

`check` knows nothing about the model: it walks the schedule and confirms that no vehicle charges twice, every task
fits its window, no charger is double-booked and the cap (if any) holds. Every constrained answer is checked by the
service against the rows too.

#### Step 2: a proven reference

```python
ref = charging.milp_reference(inst, time_limit_s=60)   # HiGHS through scipy.optimize.milp, same rows
print(ref["reference_value"], ref["optimal"], ref["upper_bound"])
```

Where HiGHS proves optimality in its time limit, the post compares with the proven optimum; where it does not, it
says "at least the reference's best", never "optimal".

#### Step 3: the whole run

```bash
python run.py --out results/ev                 # about 100, 1,000, 10,000 and 100,000 tasks; 1 and 10 s; seeds 1-3
python plot.py results/ev --figs figs
```

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

They check that the generator is deterministic and every task fits its window, that the group rows and the
pairwise rows admit exactly the valid schedules (every assignment of a small depot, with and without a power cap),
that the penalty form has the same optimum, that the HiGHS reference is the brute-force optimum, that the checker
catches double bookings and window violations, the selection rules, and the plumbing of `run.py` and `plot.py` on a
fixed canned result.
