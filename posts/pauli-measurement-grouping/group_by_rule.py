# Group Pauli measurements by their compatibility: Color the graph with exact constraints
# https://4colors-research.com/insights/pauli-measurement-grouping/

import fourcolors

strings = ["XX", "ZZ", "YY", "ZI", "IZ"]


# some qubit where both act with different Paulis
def qubitwise_conflict(a, b):
    return any(p != "I" and q != "I" and p != q for p, q in zip(a, b))


def general_conflict(a, b):  # an odd number of such qubits
    return (
        sum(p != "I" and q != "I" and p != q for p, q in zip(a, b)) % 2 == 1
    )


def group_strings(conflict, groups):
    # variable s * groups + c is 1 when string s is in group c
    n = len(strings) * groups
    m = fourcolors.qubo.to_model({}, n=n)  # no objective terms
    for s in range(len(strings)):
        # one group per string
        m.add_constraint(
            {s * groups + c: 1 for c in range(groups)}, lo=1, hi=1
        )
        for t in range(s):
            if conflict(strings[s], strings[t]):
                for c in range(groups):  # never in the same group
                    m.add_constraint(
                        {s * groups + c: 1, t * groups + c: 1}, hi=1
                    )
    result = fourcolors.qubo.solve(m, time_limit_s=1)
    if result.solution is None:
        raise RuntimeError(f"No grouping: {result.status}, {result.reason}")
    # the service's check: every row met, none violated
    print(result.constraints)
    # True: the same check, on your machine
    print(m.feasible(result.solution))
    return [
        result.solution[s * groups : (s + 1) * groups].index(1)
        for s in range(len(strings))
    ]


for conflict, groups in [(qubitwise_conflict, 3), (general_conflict, 2)]:
    group_of = group_strings(conflict, groups)
    # the measurement group of each Pauli string
    print(dict(zip(strings, group_of)))
    print(
        all(
            group_of[s] != group_of[t]
            or not conflict(strings[s], strings[t])
            # True: no incompatible pair shares a group
            for s in range(len(strings))
            for t in range(s)
        )
    )
