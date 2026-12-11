# D-Wave's published knapsack benchmark compared with a classical QUBO solver: Reproduce
# https://4colors-research.com/insights/published-qubo-showcases/

import fourcolors

# each file's optimum, from the table above
optimum = {
    "s200_2": 65253,
    "s200_3": 606929,
    "s500_1": 163054,
    "s500_2": 155718,
    "s500_3": 1586838,
    "s1000_1": 3195539,
    "s1000_2": 313797,
    "s1000_3": 3141393,
    "s2000_1": 638952,
    "s2000_2": 638347,
}

for name, best_known in optimum.items():
    # a .kp file: the item count, the capacity, then one "value weight" pair
    # per item
    numbers = [int(float(t)) for t in open(f"{name}.kp").read().split()]
    n, capacity = numbers[0], numbers[1]
    value, weight = numbers[2::2], numbers[3::2]

    # maximize the total value
    model = fourcolors.qubo.to_model({}, value, sense="max", n=n)
    # the capacity as one exact row
    model.add_constraint({i: weight[i] for i in range(n)}, hi=capacity)
    result = fourcolors.qubo.solve(
        model, time_limit_s=4 if n == 2000 else 1
    )

    if result.solution is None:
        # no answer: the status and the service's reason
        print(name, result.status, result.reason)
        continue
    chosen = [i for i in range(n) if result.solution[i] == 1]
    total_value = sum(value[i] for i in chosen)
    total_weight = sum(weight[i] for i in chosen)

    # finished: the job used its whole time limit
    print(name, result.status)
    # value of the chosen items, recomputed from the file; the optimum
    print(total_value, best_known)
    # True: the chosen items fit, checked from the file
    print(total_weight <= capacity)
    # gap to the optimum, in percent
    print(round(100 * (best_known - total_value) / best_known, 2))
