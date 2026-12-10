# Establish a classical reference before spending QPU time: Step five, bound the optimum when no proof is in reach
# https://4colors-research.com/explore/selecting-quantum-optimization-experiments/

import fourcolors

side = 3
sites = [(r, c) for r in range(side) for c in range(side)]
edges = [(i, j) for i, (r1, c1) in enumerate(sites) for j, (r2, c2) in enumerate(sites)
         if i < j and max(abs(r1 - r2), abs(c1 - c2)) == 1]

Q = {(i, j): 2 for i, j in edges}  # penalty 2 on each conflict
result = fourcolors.qubo.solve(Q, time_limit_s=1, linear=[-1] * len(sites))
if result.solution is None:
    raise RuntimeError(f"No solution: {result.status}, {result.reason}")
chosen = [k for k, x in enumerate(result.solution) if x == 1]
bound = min(len({((r + dr) // 2, (c + dc) // 2) for r, c in sites}) for dr in (0, 1) for dc in (0, 1))

print(len(edges))                                                # 20 conflict edges
print(all(not (i in chosen and j in chosen) for i, j in edges))  # True: no conflict inside the set
print(len(chosen))                                               # the size of the set found
print(bound)                                                     # no independent set is larger than this
print(len(chosen) == bound)                                      # True when the set reaches the bound: proved optimal
