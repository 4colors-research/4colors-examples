# When should you stop an optimization search?: Test a patience rule before you deploy it
# https://4colors-research.com/insights/when-to-stop-an-optimization-search/

import numpy as np
import fourcolors


def replay_patience(trajectory, patience_s, budget_s):
    """Where a patience rule would have stopped, and the best objective by then."""
    last_t, best = 0.0, None
    for step in trajectory:
        if step["t_search_s"] - last_t > patience_s:
            break
        last_t, best = step["t_search_s"], step["objective"]
    return min(last_t + patience_s, budget_s), best


def spin_glass(L, rng):
    """Couplings of +1 or -1 between neighbors on an L x L x L lattice that wraps around."""
    site = lambda x, y, z: (x % L) * L * L + (y % L) * L + z % L
    return {
        (site(x, y, z), site(x + dx, y + dy, z + dz)): int(
            rng.choice([-1, 1])
        )
        for x in range(L)
        for y in range(L)
        for z in range(L)
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    }


for sample in range(3):
    J = spin_glass(10, np.random.default_rng(sample))
    result = fourcolors.qubo.solve(J, vartype="SPIN", time_limit_s=10)
    stop_at, best_then = replay_patience(
        result.trajectory, patience_s=2, budget_s=10
    )
    # finished: the job used its whole time limit
    print(sample, result.status)
    # search seconds at which the rule would have stopped
    print(stop_at)
    # best energy at that point; best energy at the full budget
    print(best_then, result.objective)
