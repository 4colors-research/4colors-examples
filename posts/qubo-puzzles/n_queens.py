# Model N-queens, Sudoku and map coloring with exact constraints: Example 1, N-queens
# https://4colors-research.com/explore/qubo-puzzles/

import fourcolors

size = 8
# zero objective
model = fourcolors.qubo.to_model({}, [0] * (size * size), n=size * size)


def square(row, col):
    return row * size + col


for row in range(size):  # exactly one queen per row
    model.add_constraint(
        {square(row, col): 1 for col in range(size)}, lo=1, hi=1
    )
for col in range(size):  # exactly one queen per column
    model.add_constraint(
        {square(row, col): 1 for row in range(size)}, lo=1, hi=1
    )
for d in range(1 - size, size):  # at most one queen per diagonal
    cells = {
        square(r, c): 1
        for r in range(size)
        for c in range(size)
        if r - c == d
    }
    model.add_constraint(cells, hi=1)
for s in range(2 * size - 1):  # at most one queen per anti-diagonal
    cells = {
        square(r, c): 1
        for r in range(size)
        for c in range(size)
        if r + c == s
    }
    model.add_constraint(cells, hi=1)

result = fourcolors.qubo.solve(model, time_limit_s=1)

print(result.status)       # finished
# the service's check of every row: feasible True, rows_violated 0
print(result.constraints)

if result.solution is None:
    # no_feasible_found: no valid board found within the time limit
    print(result.reason["code"])
else:
    queens = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if result.solution[square(r, c)] == 1
    ]
    lines = ([r for r, c in queens], [c for r, c in queens],
             [r - c for r, c in queens], [r + c for r, c in queens])
    # one (row, column) pair per queen
    print(queens)
    # True: exactly eight nonattacking queens
    print(
        len(queens) == size
        and all(len(set(line)) == size for line in lines)
    )
