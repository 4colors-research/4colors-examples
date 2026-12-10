# Model a traveling salesperson tour with exact rows: Example 1, the visit rules as exact rows
# https://4colors-research.com/insights/traveling-salesperson-formulations/

import itertools
import fourcolors

d = [[0, 3, 4, 5],
     [3, 0, 2, 4],
     [4, 2, 0, 3],
     [5, 4, 3, 0]]
n = len(d)


def var(city, position):
    return city * n + position


def length(tour):  # closed tour, on the original distances
    return sum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


Q = {}
for t in range(n):
    for i in range(n):
        for j in range(n):
            if i != j:
                pair = tuple(sorted((var(i, t), var(j, (t + 1) % n))))
                Q[pair] = Q.get(pair, 0) + d[i][j]

model = fourcolors.qubo.to_model(Q, [0] * (n * n), n=n * n)
for i in range(n):
    model.add_constraint({var(i, t): 1 for t in range(n)}, lo=1, hi=1)  # city i appears once
for t in range(n):
    model.add_constraint({var(i, t): 1 for i in range(n)}, lo=1, hi=1)  # position t holds one city

result = fourcolors.qubo.solve(model, time_limit_s=1)
if result.solution is None:  # reason["code"] is "no_feasible_found": not a proof that none exists
    raise RuntimeError(result.reason)
tour = [next(i for i in range(n) if result.solution[var(i, t)]) for t in range(n)]

print(result.constraints)                    # the service's check: every row met
print(sorted(tour) == list(range(n)), tour)  # True: each city once; the city at each position
print(length(tour), result.objective)        # tour length recomputed, closing arc included; the same as energy
print(min(length([0, *p]) for p in itertools.permutations(range(1, n))))  # shortest tour, by enumeration
