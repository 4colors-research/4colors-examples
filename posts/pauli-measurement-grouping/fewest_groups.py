# Group Pauli measurements by their compatibility: Find the fewest groups
# https://4colors-research.com/insights/pauli-measurement-grouping/

import fourcolors

strings = ["XX", "ZZ", "YY", "ZI", "IZ"]


def conflict(a, b):  # the qubit-wise rule
    return any(p != "I" and q != "I" and p != q for p, q in zip(a, b))


edges = {(s, t) for s in range(len(strings)) for t in range(s) if conflict(strings[s], strings[t])}

color = []  # upper bound: greedy coloring in the listed order
for s in range(len(strings)):
    used = {color[t] for t in range(s) if (s, t) in edges}
    color.append(min(c for c in range(len(strings)) if c not in used))
clique = [0, 1, 2]  # XX, ZZ, YY: a lower bound if they conflict pairwise
print(max(color) + 1)                                               # 3: groups in the greedy coloring
print(all((s, t) in edges for s in clique for t in clique if s > t))  # True: so at least 3 groups

groups = max(color)  # one group fewer than the greedy coloring
n = len(strings) * groups
m = fourcolors.qubo.to_model({}, n=n)
for s in range(len(strings)):
    m.add_constraint({s * groups + c: 1 for c in range(groups)}, lo=1, hi=1)
for s, t in edges:
    for c in range(groups):
        m.add_constraint({s * groups + c: 1, t * groups + c: 1}, hi=1)
result = fourcolors.qubo.solve(m, time_limit_s=1)
if result.solution is None:
    print(result.reason["code"])        # no_feasible_found: no grouping found, not a proof by itself
else:
    print(m.feasible(result.solution))  # True: a smaller grouping, checked exactly
