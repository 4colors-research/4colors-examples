# When QUBO density matters more than variable count: A dense model where the density is real
# https://4colors-research.com/insights/qubo-density-and-representation/

import numpy as np
import fourcolors

rng = np.random.default_rng(1)
nt, nr = 16, 16                                   # transmit and receive antennas
H = rng.normal(size=(nr, nt))
sent = rng.choice([-1, 1], size=nt)
y = H @ sent + 0.3 * rng.normal(size=nr)          # what the receiver observes

G = H.T @ H
J = {(i, j): 2 * G[i, j] for i in range(nt) for j in range(i + 1, nt)}  # every pair couples
linear = list(-2 * (H.T @ y))

result = fourcolors.qubo.solve(J, linear=linear, vartype="SPIN", time_limit_s=1, seed=1)
if result.solution is None:
    raise RuntimeError("No solution returned; inspect the job status before decoding")
detected = np.array(result.solution)
print(len(J))                     # couplings: nt * (nt - 1) / 2, a fully dense model
print((detected != sent).sum())   # bit errors against the symbols that were sent
print(np.sum((y - H @ detected) ** 2) <= np.sum((y - H @ sent) ** 2))  # True when the answer fits y at least as well as the sent symbols
