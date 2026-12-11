# When linear constraints should remain linear: Example 3, Balanced partitioning
# https://4colors-research.com/explore/qubo-linear-constraints/

import fourcolors

side = 30
n = side * side
edges = [
    (r * side + c, r * side + c + 1)
    for r in range(side)
    for c in range(side - 1)
]
edges += [
    (r * side + c, (r + 1) * side + c)
    for r in range(side - 1)
    for c in range(side)
]

# each edge adds x_i + x_j - 2 x_i x_j to the cut
Q = {(i, j): -2 for i, j in edges}
linear = [0] * n
for i, j in edges:
    linear[i] += 1
    linear[j] += 1

model = fourcolors.qubo.to_model(Q, linear, n=n)
# exact balance
model.add_constraint({i: 1 for i in range(n)}, lo=n // 2, hi=n // 2)

result = fourcolors.qubo.solve(model, time_limit_s=5, seed=1)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
part = result.solution
# couplings in the cut objective: one per edge
print(len(edges))
# couplings a squared balance penalty would add
print(n * (n - 1) // 2)
# nodes in part 1: exactly half, as the row requires
print(sum(part))
# edges cut; a straight cut down the middle cuts 30
print(sum(part[i] != part[j] for i, j in edges))
