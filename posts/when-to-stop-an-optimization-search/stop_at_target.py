# When should you stop an optimization search?: Stop at a target
# https://4colors-research.com/insights/when-to-stop-an-optimization-search/

import fourcolors

Q = {(0, 1): 2}
linear = [-1, -1]
target = -1  # the energy your application accepts

job = fourcolors.qubo.submit(Q, time_limit_s=10, linear=linear)
for best in job.incumbents():
    print(best.status, best.objective)  # running, then each new best energy
    if best.objective is not None and best.objective <= target:
        break

result = job.stop()
if result.solution is None:
    # nothing to check or use
    raise RuntimeError("stopped before the first answer")

x = result.solution
energy = sum(c * x[i] for i, c in enumerate(linear)) + sum(
    c * x[i] * x[j] for (i, j), c in Q.items()
)
# stopped, or finished if the job had already ended
print(result.status)
print(result.objective)     # the best energy found
# True: the energy recomputed on your machine
print(energy == result.objective)
print(result.billed_s)      # seconds billed: only the time the job ran
