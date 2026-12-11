# When QUBO density matters more than variable count: Step four, tell real density from encoding density
# https://4colors-research.com/insights/qubo-density-and-representation/

import fourcolors

# cost[t][s]: task t in slot s
cost = [[4, 1, 3], [2, 5, 1], [3, 2, 4], [1, 3, 2]]
tasks, slots = len(cost), len(cost[0])
var = lambda t, s: t * slots + s
linear = [cost[t][s] for t in range(tasks) for s in range(slots)]
Q = {
    (var(a, s), var(b, s)): 2
    for s in range(slots)
    for a in range(tasks)
    for b in range(a + 1, tasks)
}

# Representation 1: each "one slot per task" rule as the penalty P * (sum -
# 1) ** 2
P = 20
penalty_Q = dict(Q)
for t in range(tasks):
    for s in range(slots):
        for s2 in range(s + 1, slots):
            penalty_Q[var(t, s), var(t, s2)] = 2 * P
penalty = fourcolors.qubo.to_model(
    penalty_Q, linear=[c - P for c in linear], offset=P * tasks
)

# Representation 2: the same rule as an exact row per task
exact = fourcolors.qubo.to_model(Q, linear=linear)
for t in range(tasks):
    exact.add_constraint({var(t, s): 1 for s in range(slots)}, lo=1, hi=1)

for name, model in (("penalty", penalty), ("exact rows", exact)):
    result = fourcolors.qubo.solve(model, time_limit_s=1, seed=1)
    if result.solution is None:
        raise RuntimeError(
            f"{name}: no solution returned, reason {result.reason}"
        )
    # couplings this representation stores
    print(name, model.nnz)
    print(name, result.objective)           # the best energy found
    # True: one slot per task, checked here
    print(exact.feasible(result.solution))
    # the answer's cost on the original problem
    print(exact.energy(result.solution))
