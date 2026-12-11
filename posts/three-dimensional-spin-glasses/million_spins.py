# More jobs or more seconds? Spending a search budget on a 3D spin glass: Scaling up to a million spins
# https://4colors-research.com/insights/three-dimensional-spin-glasses/

import numpy as np
import fourcolors

side, disorder = 100, 1  # 1,000,000 spins, periodic boundaries
site = np.arange(side ** 3).reshape(side, side, side)
# each site to its next neighbor along x, y and z, wrapping at the edge
bonds = np.concatenate(
    [
        np.stack([site.ravel(), np.roll(site, -1, axis).ravel()], 1)
        for axis in (2, 1, 0)
    ]
)
couplings = np.random.default_rng(disorder).choice([-1, 1], size=len(bonds))
# H = -sum J s_i s_j
Q = {(int(i), int(j)): -int(c) for (i, j), c in zip(bonds, couplings)}

model_id = fourcolors.qubo.upload(Q, vartype="SPIN")
print(model_id)  # the model's id: 64 hexadecimal digits

for seed in (1, 2, 3):
    result = fourcolors.qubo.solve(
        input_id=model_id, time_limit_s=10, seed=seed
    )
    if result.solution is None:
        raise RuntimeError(
            "No solution returned; inspect the job status before decoding"
        )
    s = np.array(result.solution)
    energy = int(-(couplings * s[bonds[:, 0]] * s[bonds[:, 1]]).sum())
    # seed, energy per spin, checked here
    print(seed, energy / side ** 3, energy == result.objective)
