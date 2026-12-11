# Schedule EV charging under a site power cap with exact rows: Step four, choose the operating objective before the search
# https://4colors-research.com/insights/binary-models-for-ev-charging/

import fourcolors

# the candidate sessions from step two: vehicle, connector, start slot,
# slots used, kW, value
sessions = [
    ("A", "C1", 0, 2, 4, 8),
    ("A", "C2", 1, 2, 4, 8),
    ("B", "C2", 0, 1, 3, 5),
    ("C", "C1", 2, 1, 4, 6),
]
site_cap_kw = 6
slots = range(max(s[2] + s[3] for s in sessions))


def plan(must_charge):
    model = fourcolors.qubo.to_model(
        {}, [s[5] for s in sessions], sense="max", n=len(sessions)
    )
    # at most one session; exactly one if the vehicle must charge
    for vehicle in {s[0] for s in sessions}:
        row = {j: 1 for j, s in enumerate(sessions) if s[0] == vehicle}
        model.add_constraint(
            row, lo=1 if vehicle in must_charge else None, hi=1
        )
    for t in slots:
        on = [j for j, s in enumerate(sessions) if s[2] <= t < s[2] + s[3]]
        # site power cap
        model.add_constraint(
            {j: sessions[j][4] for j in on}, hi=site_cap_kw
        )
        # one session per connector at a time
        for connector in {s[1] for s in sessions}:
            row = {j: 1 for j in on if sessions[j][1] == connector}
            if len(row) > 1:
                model.add_constraint(row, hi=1)
    result = fourcolors.qubo.solve(model, time_limit_s=1)
    if result.solution is None:
        return result.status, result.reason["code"]
    chosen = [s for s, bit in zip(sessions, result.solution) if bit == 1]
    # checked from the schedule, not the model
    served = must_charge <= {s[0] for s in chosen}
    return (
        result.status,
        [s[:2] for s in chosen],
        sum(s[5] for s in chosen),
        served,
    )


# ('finished', chosen sessions, schedule value, True): B charges
print(plan({"B"}))
# ('finished', 'no_feasible_found'): no schedule found that charges all
# three
print(plan({"A", "B", "C"}))
