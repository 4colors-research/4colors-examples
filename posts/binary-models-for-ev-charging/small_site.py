# Schedule EV charging under a site power cap with exact rows: Step two, build and check a small site
# https://4colors-research.com/insights/binary-models-for-ev-charging/

import fourcolors

# candidate sessions: vehicle, connector, start slot, slots used, kW, value
sessions = [
    ("A", "C1", 0, 2, 4, 8),
    ("A", "C2", 1, 2, 4, 8),
    ("B", "C2", 0, 1, 3, 5),
    ("C", "C1", 2, 1, 4, 6),
]
site_cap_kw = 6
slots = range(max(start + used for _, _, start, used, _, _ in sessions))


def runs_in(session, t):
    return session[2] <= t < session[2] + session[3]


model = fourcolors.qubo.to_model(
    {}, [s[5] for s in sessions], sense="max", n=len(sessions)
)
for vehicle in {s[0] for s in sessions}:  # at most one session per vehicle
    model.add_constraint(
        {j: 1 for j, s in enumerate(sessions) if s[0] == vehicle}, hi=1
    )
for t in slots:
    on = [j for j, s in enumerate(sessions) if runs_in(s, t)]
    if on:  # site power cap in this slot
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
    raise RuntimeError(
        "No solution returned; inspect the job status before decoding"
    )
chosen = [s for s, bit in zip(sessions, result.solution) if bit == 1]
load = [sum(s[4] for s in chosen if runs_in(s, t)) for t in slots]
busy = [(s[1], t) for s in chosen for t in slots if runs_in(s, t)]
print(result.status)               # finished
# the chosen (vehicle, connector) sessions
print([s[:2] for s in chosen])
print(sum(s[5] for s in chosen))   # schedule value, from your own data
print(load)                        # site power in kW, slot by slot
print(max(load) <= site_cap_kw)    # True: the cap holds in every slot
# True: one session per vehicle and per connector slot
print(
    len({s[0] for s in chosen}) == len(chosen)
    and len(set(busy)) == len(busy)
)
# the service's check: feasible True, rows_violated 0
print(result.constraints)
