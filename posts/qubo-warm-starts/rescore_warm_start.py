# When a previous solution helps a new optimization search: Step two, start the search from the old answer
# https://4colors-research.com/explore/qubo-warm-starts/

import fourcolors

edges = {(0, 1): 3, (1, 2): 2, (2, 3): 4, (0, 3): 1}  # today's edge weights
previous = [0, 1, 0, 1]                                # yesterday's answer: each vertex's side


def cut_value(sides):
    return sum(w for (u, v), w in edges.items() if sides[u] != sides[v])


# cut weight = sum of w * (x_u + x_v - 2 * x_u * x_v), maximized
Q = {(u, v): -2 * w for (u, v), w in edges.items()}
linear = [0] * len(previous)
for (u, v), w in edges.items():
    linear[u] += w
    linear[v] += w

result = fourcolors.qubo.solve(Q, linear=linear, sense="max", time_limit_s=1, warm_start=previous)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
changed = sum(a != b for a, b in zip(previous, result.solution))
print(cut_value(previous))                    # yesterday's answer, scored on today's weights
print(result.objective)                       # the best cut found, never below the warm start
print(cut_value(result.solution))             # the same value, computed from your own data
print(min(changed, len(previous) - changed))  # vertices that really moved (a flipped cut is the same cut)
