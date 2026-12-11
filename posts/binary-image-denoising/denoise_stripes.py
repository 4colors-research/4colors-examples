# When to use more than a graph cut for binary images: Step three, solve the model as a QUBO
# https://4colors-research.com/insights/binary-image-denoising/

import numpy as np
import fourcolors

h, w = 64, 64
rng = np.random.default_rng(1)
clean = np.zeros((h, w), dtype=int)
clean[8:56, 8:56] = 1                          # a solid square
# a block of one-pixel stripes inside it
clean[16:48, 24:56] = np.arange(24, 56) % 2
noisy = clean ^ (rng.random((h, w)) < 0.10)    # flip 10% of the pixels

# data weight, smoothing weight, stripe weight
lam, beta, gamma = 22, 13, 26
linear = [
    int(lam * (1 - 2 * noisy[r, c])) for r in range(h) for c in range(w)
]
offset = int(lam * noisy.sum())
Q = {}

# weight * [x_p != x_q] = weight * (x_p + x_q - 2 x_p x_q)
def add_pair(p, q, weight):
    linear[p] += weight
    linear[q] += weight
    Q[p, q] = Q.get((p, q), 0) - 2 * weight

for r in range(h):
    for c in range(w):
        p = r * w + c
        if c + 1 < w:
            in_stripes = 16 <= r < 48 and 24 <= c < 55
            add_pair(p, p + 1, beta - gamma if in_stripes else beta)
        if r + 1 < h:
            add_pair(p, p + w, beta)

result = fourcolors.qubo.solve(
    Q, linear=linear, offset=offset, time_limit_s=1, seed=1
)
if result.solution is None:
    raise RuntimeError(
        "No solution returned; inspect the job status before decoding"
    )
restored = np.array(result.solution).reshape(h, w)

# positive pair coefficients: test submodularity and possible variable flips
print(sum(v > 0 for v in Q.values()))
print(result.objective)                # the energy of the restored image
print(np.mean(noisy != clean))         # pixel error of the noisy input
print(np.mean(restored != clean))      # pixel error of the restored image
