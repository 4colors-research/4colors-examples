# When QUBO density matters more than variable count: Step two, build a model with a controlled degree
# https://4colors-research.com/insights/qubo-density-and-representation/

import fourcolors

n, degree = 100, 16
Q = {}
for i in range(n):
    # connect each variable to its next degree/2 neighbors
    for step in range(1, degree // 2 + 1):
        j = (i + step) % n
        Q[min(i, j), max(i, j)] = -1.0 if (i + j) % 3 else 1.0

result = fourcolors.qubo.solve(Q, time_limit_s=1)
if result.solution is None:
    raise RuntimeError(
        "No solution returned; inspect the job status before decoding"
    )
print(len(Q))             # couplings: n * degree / 2, each pair once
print(result.status)      # finished
print(result.objective)   # the best energy found
print(sum(result.solution))  # how many variables are set to 1
x = result.solution
# the same energy, recomputed here
print(sum(v * x[i] * x[j] for (i, j), v in Q.items()))
