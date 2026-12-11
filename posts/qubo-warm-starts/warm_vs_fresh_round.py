# When a previous solution helps a new optimization search: Step four, test a policy on a sequence of changes
# https://4colors-research.com/explore/qubo-warm-starts/

import random
import fourcolors

rng = random.Random(7)
n = 2000
order = list(range(n))
rng.shuffle(order)
# a ring plus a matching
pairs = [(i, (i + 1) % n) for i in range(n)] + list(
    zip(order[::2], order[1::2])
)
yesterday = {tuple(sorted(e)): rng.randint(1, 10) for e in pairs}
today = dict(yesterday)
# redraw 1% of the weights
for e in rng.sample(sorted(today), len(today) // 100):
    today[e] = rng.randint(1, 10)


# cut weight = sum of w * (x_u + x_v - 2 * x_u * x_v), maximized
def maxcut(weights):
    linear = [0] * n
    for (u, v), w in weights.items():
        linear[u] += w
        linear[v] += w
    return fourcolors.qubo.to_model(
        {e: -2 * w for e, w in weights.items()}, linear, sense="max", n=n
    )


def checked(result):
    if result.solution is None:
        raise RuntimeError(f"No answer: {result.reason}")
    return result


model = maxcut(today)
old = checked(
    fourcolors.qubo.solve(maxcut(yesterday), time_limit_s=1, seed=1)
).solution
fresh = checked(fourcolors.qubo.solve(model, time_limit_s=1, seed=2))
warm = checked(
    fourcolors.qubo.solve(model, time_limit_s=1, seed=2, warm_start=old)
)
moved = sum(a != b for a, b in zip(old, warm.solution))
# 1. yesterday's answer, re-scored on today's weights
print(model.energy(old))
print(fresh.objective)        # 2. fresh search on today's model
print(warm.objective)         # 3. warm search: never below the first line
# vertices the warm search moved, a mirrored cut counted as the same
print(min(moved, n - moved))
