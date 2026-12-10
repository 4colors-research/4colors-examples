# When linear constraints should remain linear: Example 2, Portfolio cardinality
# https://4colors-research.com/explore/qubo-linear-constraints/

# --- post block 3 ---
import numpy as np
import fourcolors

mu = np.array([0.10, 0.08, 0.05, 0.07, 0.12, 0.04, 0.09, 0.06])   # expected returns
vol = np.array([0.30, 0.20, 0.10, 0.18, 0.35, 0.08, 0.25, 0.15])  # volatilities
corr = 0.3 + 0.7 * np.eye(len(mu))
Sigma = corr * np.outer(vol, vol)
k, risk_aversion = 3, 4.0

Q = risk_aversion * Sigma / k**2 - np.diag(mu / k)
model = fourcolors.qubo.to_model(Q)
model.add_constraint({i: 1 for i in range(len(mu))}, lo=k, hi=k)  # exactly k assets

result = fourcolors.qubo.solve(model, time_limit_s=1, seed=1)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
chosen = [i for i, x in enumerate(result.solution) if x]
print(chosen)                           # the k assets held
print(model.feasible(result.solution))  # True: exactly k assets, checked on your machine
print(result.objective)                 # risk_aversion * variance - expected return of that portfolio

# --- post block 4 ---
lam = 1.0  # penalty weight
n = len(mu)
# lam * (sum(x) - k)^2 = lam * (x^T (J - I) x + (1 - 2k) sum(x) + k^2), with J the all-ones matrix
P = Q + lam * (np.ones((n, n)) - np.eye(n)) + lam * (1 - 2 * k) * np.eye(n)
penalized = fourcolors.qubo.to_model(P, offset=lam * k**2)

result = fourcolors.qubo.solve(penalized, time_limit_s=1, seed=1)
if result.solution is None:
    raise RuntimeError(f"No answer: {result.reason}")
print([i for i, x in enumerate(result.solution) if x])  # the assets held
print(model.feasible(result.solution))                  # True only if exactly k: the penalty does not enforce it
