# When linear constraints should remain linear: Example 4, Aircraft loading
# https://4colors-research.com/explore/qubo-linear-constraints/

import fourcolors

weight = [1800, 1500, 1200, 2200, 900, 1600, 1100, 2000, 1300, 700]  # kg per pallet
arm = [-6, -4, -2, 2, 4, 6]                                         # m from the reference point
limit = [2000, 2200, 2500, 2500, 2200, 2000]                        # kg per position
P, S = len(weight), len(arm)


def var(p, s):
    return p * S + s


value = [weight[p] for p in range(P) for s in range(S)]
model = fourcolors.qubo.to_model({}, value, sense="max", n=P * S)  # weight loaded, maximized
for p in range(P):  # a pallet goes in one position at most
    model.add_constraint({var(p, s): 1 for s in range(S)}, hi=1)
for s in range(S):  # one pallet per position, within its limit
    model.add_constraint({var(p, s): 1 for p in range(P)}, hi=1)
    model.add_constraint({var(p, s): weight[p] for p in range(P)}, hi=limit[s])
model.add_constraint({var(p, s): weight[p] * arm[s] for p in range(P) for s in range(S)}, lo=-2000, hi=2000)

result = fourcolors.qubo.solve(model, time_limit_s=1, seed=1)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
plan = [(p, arm[s]) for p in range(P) for s in range(S) if result.solution[var(p, s)]]
print(plan)                                 # (pallet, arm) for each loaded pallet
print(result.objective)                     # kg loaded
print(sum(weight[p] * a for p, a in plan))  # the moment in kg m, within -2,000 to 2,000
print(model.feasible(result.solution))      # True: every row holds, checked on your machine
