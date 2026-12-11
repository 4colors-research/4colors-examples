# More jobs or more seconds? Spending a search budget on a 3D spin glass: Run several jobs on one disorder sample, and read what a running job reports
# https://4colors-research.com/insights/three-dimensional-spin-glasses/

# --- post block 1 ---
import numpy as np
import fourcolors

# 8,000 spins; the disorder number fixes the couplings
side, disorder = 20, 1

site = np.arange(side ** 3).reshape(side, side, side)
bonds = np.concatenate([
    # x neighbors
    np.stack([site[:, :, :-1].ravel(), site[:, :, 1:].ravel()], 1),
    # y neighbors
    np.stack([site[:, :-1, :].ravel(), site[:, 1:, :].ravel()], 1),
    # z neighbors
    np.stack([site[:-1, :, :].ravel(), site[1:, :, :].ravel()], 1),
])
couplings = np.random.default_rng(disorder).choice([-1, 1], size=len(bonds))
# H = -sum J s_i s_j
Q = {(int(i), int(j)): -int(c) for (i, j), c in zip(bonds, couplings)}

best = None
for seed in (1, 2, 3, 4, 5):
    result = fourcolors.qubo.solve(
        Q, time_limit_s=1, vartype="SPIN", seed=seed
    )
    if result.solution is None:
        raise RuntimeError(
            "No solution returned; inspect the job status before decoding"
        )
    s = np.array(result.solution)
    energy = int(-(couplings * s[bonds[:, 0]] * s[bonds[:, 1]]).sum())
    # seed, best energy found, checked here
    print(seed, result.objective, energy == result.objective)
    best = result.objective if best is None else min(best, result.objective)

# the lowest energy over the five seeds: keep this one for the disorder
# sample
print(best)

# --- post block 2 ---
result = fourcolors.qubo.solve(Q, time_limit_s=3, vartype="SPIN", seed=1)
if result.solution is None:
    raise RuntimeError(
        "No solution returned; inspect the job status before decoding"
    )

for step in result.trajectory:  # every published improvement, oldest first
    # report time in seconds, best energy per spin
    print(step["t_search_s"], step["objective"] / side ** 3)

# True: the last report is the final answer
print(result.trajectory[-1]["objective"] == result.objective)
print(result.billed_s)  # seconds billed for this job
