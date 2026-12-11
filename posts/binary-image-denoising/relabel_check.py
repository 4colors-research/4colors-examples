# When to use more than a graph cut for binary images: Step two, check whether a relabeling removes them
# https://4colors-research.com/insights/binary-image-denoising/

import numpy as np

h, w = 512, 512
# the striped block: rows 64-255, columns 307-485
top, bottom, left, right = 64, 256, 307, 486
# pair (r, c)-(r, c+1): +1 attractive, -1 repulsive
sign_h = np.ones((h, w - 1), dtype=int)
sign_v = np.ones((h - 1, w), dtype=int)       # pair (r, c)-(r+1, c)
# horizontal pairs inside the block reward stripes
sign_h[top:bottom, left:right - 1] = -1

def count(sign_h, sign_v):
    # sign product per 2 x 2 square
    square = sign_h[:-1, :] * sign_h[1:, :] * sign_v[:, :-1] * sign_v[:, 1:]
    return int((sign_h < 0).sum() + (sign_v < 0).sum()), int(
        (square < 0).sum()
    )

flip = np.ones((h, w), dtype=int)
# relabel every other column of the block, from its first
flip[top:bottom, left:right:2] = -1
print(sign_h.size + sign_v.size)              # neighbor pairs
# repulsive pairs, frustrated 2 x 2 squares
print(count(sign_h, sign_v))
# the same after relabeling
print(
    count(
        sign_h * flip[:, :-1] * flip[:, 1:],
        sign_v * flip[:-1, :] * flip[1:, :],
    )
)
