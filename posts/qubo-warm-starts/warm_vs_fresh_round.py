# When a previous solution helps a new optimization search: Step four, test a policy on a sequence of changes
# https://4colors-research.com/explore/qubo-warm-starts/

import random
import fourcolors

rng = random.Random(7)
n = 2000
order = list(range(n))
rng.shuffle(order)
pairs = [(i, (i + 1) % n) for i in range(n)] + list(zip(order[::2], order[1::2]))  # a ring plus a matching
yesterday = {tuple(sorted(e)): rng.randint(1, 10) for e in pairs}
today = dict(yesterday)
for e in rng.sample(sorted(today), len(today) // 100):  # redraw 1% of the weights
    today[e] = rng.randint(1, 10)


def maxcut(weights):  # cut weight = sum of w * (x_u + x_v - 2 * x_u * x_v), maximized
    linear = [0] * n
    for (u, v), w in weights.items():
        linear[u] += w
        linear[v] += w
    return fourcolors.qubo.to_model({e: -2 * w for e, w in weights.items()}, linear, sense="max", n=n)


def checked(result):
    if result.solution is None:
        raise RuntimeError(f"No answer: {result.reason}")
    return result


model = maxcut(today)
old = checked(fourcolors.qubo.solve(maxcut(yesterday), time_limit_s=1, seed=1)).solution
fresh = checked(fourcolors.qubo.solve(model, time_limit_s=1, seed=2))
warm = checked(fourcolors.qubo.solve(model, time_limit_s=1, seed=2, warm_start=old))
moved = sum(a != b for a, b in zip(old, warm.solution))
print(model.energy(old))      # 1. yesterday's answer, re-scored on today's weights
print(fresh.objective)        # 2. fresh search on today's model
print(warm.objective)         # 3. warm search: never below the first line
print(min(moved, n - moved))  # vertices the warm search moved, a mirrored cut counted as the same
