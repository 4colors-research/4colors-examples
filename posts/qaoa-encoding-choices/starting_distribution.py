# QAOA circuit design: encoding choices change the workload: The starting distribution differs too
# https://4colors-research.com/insights/qaoa-encoding-choices/

from fractions import Fraction
from itertools import product


def one_hot(bits):
    return bits.index(1) if sum(bits) == 1 else None


penalty = [one_hot(list(b)) for b in product((0, 1), repeat=3)]  # all 8 patterns
xy = [0, 1, 2]  # the ideal single-excitation state: one color each
binary = [min(k, 2) for k in range(4)]  # four patterns, three colors


def start(colors):
    pairs = list(product(colors, repeat=2))
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    feasible = Fraction(len(valid), len(pairs))
    expected_cut = Fraction(sum(a != b for a, b in valid), len(pairs))
    return feasible, expected_cut


for name, colors in [("penalty", penalty), ("XY", xy), ("binary", binary)]:
    print(name, *start(colors))  # fraction of valid samples, expected cut
