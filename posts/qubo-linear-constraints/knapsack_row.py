# When linear constraints should remain linear: Example 1, Step 2: Solve with the row
# https://4colors-research.com/explore/qubo-linear-constraints/

import fourcolors

weights = [2, 3, 5, 7]
values = [4, 6, 8, 11]
capacity = 10

model = fourcolors.qubo.to_model({}, values, sense="max", n=len(values))  # total value, maximized
model.add_constraint(dict(enumerate(weights)), hi=capacity)              # total weight <= capacity

result = fourcolors.qubo.solve(model, time_limit_s=1)
if result.solution is None:  # reason code no_feasible_found: no answer met the row in time
    raise RuntimeError(f"No answer: {result.reason}")
chosen = [i for i, bit in enumerate(result.solution) if bit == 1]
print(result.status)                                # finished
print(chosen)                                       # the chosen items
print(sum(values[i] for i in chosen))               # their total value, from your own data
print(sum(weights[i] for i in chosen) <= capacity)  # True: the weight limit holds
print(result.constraints)                           # the service's check: feasible True, rows_violated 0
