# The binary paint-shop problem: fewer color changes in a fixed sequence: Build and solve the model, steps 1 to 3
# https://4colors-research.com/insights/binary-paint-shop-model/

# --- post block 1 ---
import itertools
import fourcolors


def paint_model(sequence):  # x[car] is the color of the car's first occurrence; the second gets 1 - x[car]
    index = {car: i for i, car in enumerate(dict.fromkeys(sequence))}
    seen, occurrence = set(), []  # (variable, is_second_occurrence) per position
    for car in sequence:
        occurrence.append((index[car], car in seen))
        seen.add(car)
    Q, linear, offset = {}, [0] * len(index), 0
    for (a, second_a), (b, second_b) in zip(occurrence, occurrence[1:]):
        sa, ca = (-1, 1) if second_a else (1, 0)  # color = sa * x[a] + ca
        sb, cb = (-1, 1) if second_b else (1, 0)
        offset += ca + cb - 2 * ca * cb  # a change between colors p and q is p + q - 2pq
        linear[a] += sa - 2 * sa * cb
        linear[b] += sb - 2 * sb * ca
        if a == b:
            linear[a] += -2 * sa * sb  # x * x = x
        else:
            key = (min(a, b), max(a, b))
            Q[key] = Q.get(key, 0) - 2 * sa * sb
    return Q, linear, offset, occurrence


def paint_colors(x, occurrence):
    return [x[v] if not second else 1 - x[v] for v, second in occurrence]


def count_changes(paint):
    return sum(p != q for p, q in zip(paint, paint[1:]))


Q, linear, offset, occurrence = paint_model("ABACBC")
model = fourcolors.qubo.to_model(Q, linear, offset=offset, n=len(linear))
counts = {}
for x in itertools.product([0, 1], repeat=len(linear)):
    paint = "".join(map(str, paint_colors(x, occurrence)))
    counts[paint] = count_changes(paint)
    assert model.energy(x) == counts[paint]  # the energy equals the direct count, for every assignment
best = min(counts.values())
print(best)                                             # 2: the fewest color changes
print(sorted(p for p, c in counts.items() if c == best))  # the optimal color sequences, 001110 among them

# --- post block 2 ---
import numpy as np
import fourcolors

rng = np.random.default_rng(1)
sequence = [int(car) for car in rng.permutation(np.repeat(np.arange(100), 2))]  # 100 cars, each twice
Q, linear, offset, occurrence = paint_model(sequence)

result = fourcolors.qubo.solve(Q, linear=linear, offset=offset, time_limit_s=1, seed=1)
if result.solution is None:  # no answer: read the status and reason before decoding
    raise RuntimeError(f"no solution: {result.status}, {result.reason}")
paint = paint_colors(result.solution, occurrence)
print(result.status)          # finished
print(count_changes(paint))   # color changes, recounted from the decoded colors
print(result.objective)       # the model's energy with its offset: the same number
print(result.billed_s)        # execution time billed for this job, in seconds

# --- post block 3 ---
import fourcolors


def greedy(sequence):  # a first occurrence copies the previous color (0 at the start)
    first, plan = {}, []
    for car in sequence:
        if car not in first:
            first[car] = plan[-1] if plan else 0
            plan.append(first[car])
        else:
            plan.append(1 - first[car])
    return plan


greedy_paint = greedy(sequence)
for plan in (greedy_paint, paint):  # each car appears twice and gets both colors
    for car in set(sequence):
        assert sorted(c for c, s in zip(plan, sequence) if s == car) == [0, 1]
assert count_changes([1 - c for c in paint]) == count_changes(paint)  # swapping all colors keeps the count
greedy_x = [greedy_paint[sequence.index(car)] for car in dict.fromkeys(sequence)]  # first-occurrence colors
model = fourcolors.qubo.to_model(Q, linear, offset=offset, n=len(linear))
assert model.energy(greedy_x) == count_changes(greedy_paint)  # the model scores greedy's plan the same way
print(count_changes(greedy_paint))  # greedy's color changes on the same sequence
print(count_changes(paint))         # the solver's color changes
