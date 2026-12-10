# When linear constraints should remain linear: Example 1, Step 3: Build the penalty form
# https://4colors-research.com/explore/qubo-linear-constraints/

import fourcolors

weights = [2, 3, 5, 7]
values = [4, 6, 8, 11]
capacity = 10

slack = [1, 2, 4, capacity - 7]  # slack bits: 1, 2, 4, 3 add up to any value from 0 to 10
coef = weights + slack           # sum(coef * x) = total weight + slack
A = sum(values) + 1              # penalty weight

# minimize -value + A * (sum(coef * x) - capacity)^2, expanded with x * x = x
linear = [A * (c * c - 2 * capacity * c) for c in coef]
for i, v in enumerate(values):
    linear[i] -= v
Q = {(i, j): 2 * A * coef[i] * coef[j] for i in range(len(coef)) for j in range(i + 1, len(coef))}
model = fourcolors.qubo.to_model(Q, linear, offset=A * capacity**2)

result = fourcolors.qubo.solve(model, time_limit_s=1)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
chosen = [i for i in range(len(weights)) if result.solution[i] == 1]
print(model.n, model.nnz)                           # variables and couplings: items plus slack bits, every pair coupled
print(chosen)                                       # the chosen items
print(sum(weights[i] for i in chosen) <= capacity)  # check it yourself: the penalty does not enforce the limit
print(sum(values[i] for i in chosen))               # total value, from your own data
