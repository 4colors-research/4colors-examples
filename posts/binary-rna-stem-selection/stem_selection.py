# RNA folding as a binary stem-selection problem: The model in code, steps 1 and 2
# https://4colors-research.com/insights/binary-rna-stem-selection/

# --- post block 1 ---
import fourcolors

# three hand-made candidate stems, each a list of base pairs (i, j)
stems = [
    [(3, 24), (4, 23), (5, 22), (6, 21), (7, 20)],
    [(10, 26), (11, 25), (12, 24), (13, 23)],
    [(3, 22), (4, 21), (5, 20), (6, 19)],
]
c_B, c_L, c_P = 1, 10, 0.5  # the paper's parameters
lengths = [len(stem) for stem in stems]
# the authors' code uses the longest candidate stem as the reference length
mu = max(lengths)
bases = [{b for pair in stem for b in pair} for stem in stems]


def crosses(a, b):  # the outer pairs interleave: a pseudoknot
    (i, j), (k, l) = a[0], b[0]
    return i < k < j < l or k < i < l < j


# factor 2: the authors' code; factor 1: the printed equations
def coupling(i, j, factor):
    value = -factor * c_B * lengths[i] * lengths[j]
    if crosses(stems[i], stems[j]):
        # at c_P = 0.5 this equals the printed c_P * value
        value += c_P * abs(value)
    return value


linear = [c_L * (k - mu) ** 2 - c_B * k * k for k in lengths]
pairs = [
    (i, j) for i in range(len(stems)) for j in range(i + 1, len(stems))
]
Q = {
    (i, j): coupling(i, j, 2)
    for i, j in pairs
    if bases[i].isdisjoint(bases[j])
}

model = fourcolors.qubo.to_model(Q, linear, n=len(stems))
# each base in at most one chosen stem
for b in sorted(set().union(*bases)):
    row = {i: 1 for i, used in enumerate(bases) if b in used}
    if len(row) > 1:
        model.add_constraint(row, hi=1)

result = fourcolors.qubo.solve(model, time_limit_s=1)
# no answer: read the status and reason before decoding
if result.solution is None:
    raise RuntimeError(f"no solution: {result.status}, {result.reason}")
chosen = [i for i, x in enumerate(result.solution) if x == 1]
print(result.status)                                # finished
print(chosen)                                       # the chosen stems
# the model energy of that structure
print(result.objective)
# the service's check: no base used twice
print(result.constraints)
# the same check on your machine: True
print(model.feasible(result.solution))

# --- post block 2 ---
import fourcolors

penalty = 500000  # the authors' coupling for two stems that share a base
reference = set(stems[0])  # illustrative reference base pairs


def f1(predicted, true):  # 2 TP / (2 TP + FP + FN)
    return 2 * len(predicted & true) / (len(predicted) + len(true))


for name, factor in [("code", 2), ("printed", 1)]:
    Q = {
        (i, j): (
            coupling(i, j, factor)
            if bases[i].isdisjoint(bases[j])
            else penalty
        )
        for i, j in pairs
    }
    result = fourcolors.qubo.solve(Q, linear=linear, time_limit_s=1)
    if result.solution is None:
        raise RuntimeError(f"no solution: {result.status}, {result.reason}")
    chosen = [i for i, x in enumerate(result.solution) if x == 1]
    assert all(
        bases[i].isdisjoint(bases[j])
        for i, j in pairs
        if i in chosen and j in chosen
    )
    predicted = {pair for i in chosen for pair in stems[i]}
    # convention, chosen stems, model energy
    print(name, chosen, result.objective)
    # agreement with the reference pairs, from 0 to 1
    print(f1(predicted, reference))
