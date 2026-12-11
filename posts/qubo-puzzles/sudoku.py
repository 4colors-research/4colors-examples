# Model N-queens, Sudoku and map coloring with exact constraints: Example 2, Sudoku
# https://4colors-research.com/explore/qubo-puzzles/

import fourcolors

puzzle = [  # a widely used 30-clue example puzzle; 0 is an empty cell
    "530070000", "600195000", "098000060",
    "800060003", "400803001", "700020006",
    "060000280", "000419005", "000080079",
]
grid = [[int(ch) for ch in line] for line in puzzle]


# the row, column and box groups that digit d in cell (r, c) belongs to
def groups_of(r, c, d):
    return {("row", r, d), ("col", c, d), ("box", r // 3 * 3 + c // 3, d)}


placed = set().union(
    *(
        groups_of(r, c, grid[r][c])
        for r in range(9)
        for c in range(9)
        if grid[r][c]
    )
)
choices = [
    (r, c, d)
    for r in range(9)
    for c in range(9)
    for d in range(1, 10)
    # candidate elimination
    if grid[r][c] == 0 and not groups_of(r, c, d) & placed
]

# zero objective
model = fourcolors.qubo.to_model({}, [0] * len(choices), n=len(choices))
exactly_one = {}
for j, (r, c, d) in enumerate(choices):
    for group in groups_of(r, c, d) | {("cell", r, c)}:
        exactly_one.setdefault(group, {})[j] = 1
# exactly one choice per open cell and per missing digit in each group
for terms in exactly_one.values():
    model.add_constraint(terms, lo=1, hi=1)
# 153 204: variables and rows after elimination
print(len(choices), model.m)

result = fourcolors.qubo.solve(model, time_limit_s=5)
print(result.status)  # finished

if result.solution is None:
    # no_feasible_found: no valid grid found within the time limit
    print(result.reason["code"])
else:
    for j, bit in enumerate(result.solution):
        if bit == 1:
            r, c, d = choices[j]
            grid[r][c] = d
    # the completed grid, one row per line
    print(*("".join(map(str, line)) for line in grid), sep="\n")
    units = (
        [[(r, c) for c in range(9)] for r in range(9)]
        + [[(r, c) for r in range(9)] for c in range(9)]
        + [
            [(b // 3 * 3 + i // 3, b % 3 * 3 + i % 3) for i in range(9)]
            for b in range(9)
        ]
    )
    # True: a valid grid
    print(
        all(
            sorted(grid[r][c] for r, c in unit) == list(range(1, 10))
            for unit in units
        )
    )
