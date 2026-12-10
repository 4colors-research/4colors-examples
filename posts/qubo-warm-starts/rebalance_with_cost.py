# When a previous solution helps a new optimization search: When keeping a decision is part of the objective
# https://4colors-research.com/explore/qubo-warm-starts/

import fourcolors

scores = [8, 6, 7, 1]  # today's score per asset, higher is better
held = [1, 1, 0, 0]    # yesterday's portfolio: assets 0 and 1
k, cost = 2, 1         # hold exactly k assets; cost per asset added or removed

# score - cost * |x_i - held_i|, with |x_i - held_i| = held_i + (1 - 2 * held_i) * x_i
linear = [s - cost * (1 - 2 * h) for s, h in zip(scores, held)]
model = fourcolors.qubo.to_model({}, linear, sense="max", offset=-cost * sum(held), n=len(scores))
model.add_constraint({i: 1 for i in range(len(scores))}, lo=k, hi=k)  # exactly k assets

result = fourcolors.qubo.solve(model, time_limit_s=1, warm_start=held)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
print([i for i, x in enumerate(result.solution) if x])  # the assets held today
print(result.objective)                                # total score, net of trading cost
print(model.feasible(result.solution))                 # True: exactly k assets, checked on your machine
