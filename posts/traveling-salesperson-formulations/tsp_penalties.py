# Model a traveling salesperson tour with exact rows: Example 2, the same tour with penalties
# https://4colors-research.com/insights/traveling-salesperson-formulations/

import itertools
import fourcolors

d = [[0, 3, 4, 5],
     [3, 0, 2, 4],
     [4, 2, 0, 3],
     [5, 4, 3, 0]]
n = len(d)
# penalty weight: no tour is longer than n times the largest distance
A = n * max(max(row) for row in d)


def var(city, position):
    return city * n + position


Q = {
    (var(i, t), var(j, (t + 1) % n)): d[i][j]
    for t in range(n)
    for i in range(n)
    for j in range(n)
    if i != j
}
linear = [0] * (n * n)
groups = [[var(i, t) for t in range(n)] for i in range(n)] + [
    [var(i, t) for i in range(n)] for t in range(n)
]
for group in groups:  # A * (1 - sum of the group)**2, expanded
    for v in group:
        linear[v] -= A
    for u, v in itertools.combinations(group, 2):
        Q[(u, v)] = Q.get((u, v), 0) + 2 * A
model = fourcolors.qubo.to_model(Q, linear, offset=A * len(groups), n=n * n)

result = fourcolors.qubo.solve(model, time_limit_s=1)
if result.solution is None:
    raise RuntimeError(result.reason)
grid = [[result.solution[var(i, t)] for t in range(n)] for i in range(n)]
if any(sum(row) != 1 for row in grid) or any(
    sum(column) != 1 for column in zip(*grid)
):
    raise ValueError("a visit rule is broken: raise A or search longer")
tour = [row.index(1) for row in zip(*grid)]
print(tour)  # the city at each position
# tour length; energy
print(
    sum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1])),
    result.objective,
)
