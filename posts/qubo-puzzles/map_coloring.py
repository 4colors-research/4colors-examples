# Model N-queens, Sudoku and map coloring with exact constraints: Example 3, map coloring
# https://4colors-research.com/explore/qubo-puzzles/

import fourcolors

borders = """
    AL-FL AL-GA AL-MS AL-TN AR-LA AR-MO AR-MS AR-OK AR-TN AR-TX AZ-CA AZ-NM
    AZ-NV AZ-UT CA-NV CA-OR CO-KS CO-NE CO-NM CO-OK CO-UT CO-WY CT-MA CT-NY
    CT-RI DC-MD DC-VA DE-MD DE-NJ DE-PA FL-GA GA-NC GA-SC GA-TN IA-IL IA-MN
    IA-MO IA-NE IA-SD IA-WI ID-MT ID-NV ID-OR ID-UT ID-WA ID-WY IL-IN IL-KY
    IL-MO IL-WI IN-KY IN-MI IN-OH KS-MO KS-NE KS-OK KY-MO KY-OH KY-TN KY-VA
    KY-WV LA-MS LA-TX MA-NH MA-NY MA-RI MA-VT MD-PA MD-VA MD-WV ME-NH MI-OH
    MI-WI MN-ND MN-SD MN-WI MO-NE MO-OK MO-TN MS-TN MT-ND MT-SD MT-WY NC-SC
    NC-TN NC-VA ND-SD NE-SD NE-WY NH-VT NJ-NY NJ-PA NM-OK NM-TX NV-OR NV-UT
    NY-PA NY-VT OH-PA OH-WV OK-TX OR-WA PA-WV SD-WY TN-VA UT-WY VA-WV
""".split()
edges = [tuple(border.split("-")) for border in borders]
states = sorted({state for edge in edges for state in edge})


def color_map(k, forbidden):
    var = {
        (s, c): i * k + c for i, s in enumerate(states) for c in range(k)
    }
    clashes = (
        {}
        if forbidden
        else {(var[u, c], var[v, c]): 1 for u, v in edges for c in range(k)}
    )
    # costly form: clashes in the objective
    model = fourcolors.qubo.to_model(clashes, [0] * len(var), n=len(var))
    for s in states:  # exactly one color per state
        model.add_constraint({var[s, c]: 1 for c in range(k)}, lo=1, hi=1)
    if forbidden:  # neighbors never share a color
        for u, v in edges:
            for c in range(k):
                model.add_constraint({var[u, c]: 1, var[v, c]: 1}, hi=1)
    result = fourcolors.qubo.solve(model, time_limit_s=5)
    if result.solution is None:
        return result.status, result.reason["code"]
    picked = {
        s: [c for c in range(k) if result.solution[var[s, c]] == 1]
        for s in states
    }
    if any(len(colors) != 1 for colors in picked.values()):
        return result.status, "invalid: a state without exactly one color"
    # clashes, counted on the map
    return result.status, sum(picked[u] == picked[v] for u, v in edges)


print(color_map(4, forbidden=True))   # ('finished', 0): a proper coloring
# ('finished', fewest clashing borders found); the exact minimum is 2
print(color_map(3, forbidden=False))
# ('finished', 'no_feasible_found'): no proper coloring found
print(color_map(3, forbidden=True))
