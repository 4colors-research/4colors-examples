# Establish a classical reference before spending QPU time: Step two, solve and check a small graph
# https://4colors-research.com/explore/selecting-quantum-optimization-experiments/

import fourcolors

n = 5
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]

model = fourcolors.qubo.to_model({}, [1] * n, sense="max", n=n)  # count the chosen vertices
for i, j in edges:  # never both endpoints of an edge
    model.add_constraint({i: 1, j: 1}, hi=1)

result = fourcolors.qubo.solve(model, time_limit_s=1)
if result.solution is None:
    raise RuntimeError(f"No solution: {result.status}, {result.reason}")
chosen = [i for i, x in enumerate(result.solution) if x == 1]
print(result.status)                                          # finished
print(chosen)                                                 # the chosen vertices
print(len(chosen))                                            # the size of the independent set
print(all(not (i in chosen and j in chosen) for i, j in edges))  # True: no edge inside the set
print(result.constraints)                                     # the service's check: feasible True, rows_violated 0
