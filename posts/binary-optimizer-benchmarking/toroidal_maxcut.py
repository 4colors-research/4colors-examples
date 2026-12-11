# How to benchmark binary optimizers on the original objective: Step one, build the model and score it yourself
# https://4colors-research.com/explore/binary-optimizer-benchmarking/

import random
import statistics
import fourcolors

# 10,000 nodes on a torus, each joined to its right and lower neighbor
side = 100
rng = random.Random(7)
edges = {}
for r in range(side):
    for c in range(side):
        v = r * side + c
        edges[v, r * side + (c + 1) % side] = rng.choice([-1, 1])
        edges[v, ((r + 1) % side) * side + c] = rng.choice([-1, 1])

# the contract's scorer: the original weights and the returned spins only
def cut_value(spins):
    return sum(w for (i, j), w in edges.items() if spins[i] != spins[j])

# the cut is sum w_ij (1 - s_i s_j) / 2, so maximizing it means minimizing
# sum w_ij s_i s_j
cuts, errors = [], []
for seed in (1, 2, 3):  # declared before the first run
    try:
        result = fourcolors.qubo.solve(
            edges, vartype="SPIN", time_limit_s=10, seed=seed
        )
    except fourcolors.JobFailed as err:
        # a failed job is reported as an error, never as a score
        errors.append((seed, err.code))
        continue
    if result.solution is None:
        errors.append((seed, result.status))
        continue
    cut = cut_value(result.solution)
    cuts.append(cut)
    # seed, cut, agrees with the reported energy
    print(seed, cut, cut == (sum(edges.values()) - result.objective) / 2)

if cuts:
    # median cut and its range over the seeds
    print(statistics.median(cuts), min(cuts), max(cuts))
print(errors)  # failed seeds with their error codes, reported apart
