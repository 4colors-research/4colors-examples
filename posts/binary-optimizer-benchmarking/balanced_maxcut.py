# How to benchmark binary optimizers on the original objective: Step three, hold the model fixed when you compare formulations
# https://4colors-research.com/explore/binary-optimizer-benchmarking/

import random
import fourcolors

side = 32  # 1,024 nodes, weights +1 and -1
rng = random.Random(7)
edges = {}
for r in range(side):
    for c in range(side):
        v = r * side + c
        edges[v, r * side + (c + 1) % side] = rng.choice([-1, 1])
        edges[v, ((r + 1) % side) * side + c] = rng.choice([-1, 1])
n, half = side * side, side * side // 2

linear, Q, degree = [0] * n, {}, [0] * n
for (i, j), w in edges.items():  # -cut = sum w_ij (2 x_i x_j - x_i - x_j)
    linear[i] -= w
    linear[j] -= w
    Q[i, j] = Q.get((i, j), 0) + 2 * w
    degree[i] += abs(w)
    degree[j] += abs(w)

row_arm = fourcolors.qubo.to_model(Q, linear)
# exactly half on each side
row_arm.add_constraint({i: 1 for i in range(n)}, lo=half, hi=half)

# P (sum x_i - n/2)^2, expanded: 2P on every pair, P (1 - n) on every x_i, P
# (n/2)^2 offset
P = max(degree) + 1
pairs = {(i, j): 2 * P for i in range(n) for j in range(i + 1, n)}
for key, value in Q.items():
    pairs[key] = pairs.get(key, 0) + value  # (i, j) and (j, i) add up
penalty_arm = fourcolors.qubo.to_model(
    pairs, [a + P * (1 - n) for a in linear], offset=P * half * half
)

for name, model in (("exact row", row_arm), ("penalty", penalty_arm)):
    for seed in (1, 2, 3):
        result = fourcolors.qubo.solve(model, time_limit_s=1, seed=seed)
        if result.solution is None:
            # no answer: an error, not a score
            print(name, seed, result.reason)
            continue
        x = result.solution
        cut = sum(w for (i, j), w in edges.items() if x[i] != x[j])
        # arm, seed, cut from the bits, balanced
        print(name, seed, cut, sum(x) == half)
