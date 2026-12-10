# When to use more than a graph cut for binary images: Step four, check against a graph cut on the smooth model
# https://4colors-research.com/insights/binary-image-denoising/

import networkx as nx
import numpy as np

h, w = 64, 64
rng = np.random.default_rng(1)
clean = np.zeros((h, w), dtype=int)
clean[8:56, 8:56] = 1
clean[16:48, 24:56] = np.arange(24, 56) % 2
noisy = clean ^ (rng.random((h, w)) < 0.10)   # the same noisy image as in step three
lam, beta = 22, 13

graph = nx.DiGraph()
for r in range(h):
    for c in range(w):
        graph.add_edge("s", (r, c), capacity=lam * (1 - noisy[r, c]))  # cut when the pixel is labeled 1
        graph.add_edge((r, c), "t", capacity=lam * noisy[r, c])        # cut when the pixel is labeled 0
        for q in ((r, c + 1), (r + 1, c)):
            if q[0] < h and q[1] < w:
                graph.add_edge((r, c), q, capacity=beta)
                graph.add_edge(q, (r, c), capacity=beta)

cut_value, (_, sink_side) = nx.minimum_cut(graph, "s", "t")
exact = np.zeros((h, w), dtype=int)
for pixel in sink_side - {"t"}:
    exact[pixel] = 1
energy = lam * (exact != noisy).sum() + beta * ((exact[:, 1:] != exact[:, :-1]).sum() + (exact[1:] != exact[:-1]).sum())
print(cut_value)                    # the exact minimum energy of the smooth model
print(energy == cut_value)          # True: the decoded image has exactly that energy
print(np.mean(exact != clean))      # pixel error of the exact restoration
