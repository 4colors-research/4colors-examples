# When should you stop an optimization search?: Stop at a deadline, with a fallback
# https://4colors-research.com/insights/when-to-stop-an-optimization-search/

import fourcolors

Q = {(0, 1): 2}
linear = [-1, -1]
previous_plan = [1, 0]  # the plan already in use: the fallback

job = fourcolors.qubo.submit(Q, time_limit_s=30, linear=linear)
try:
    result = job.result(timeout=10)  # wait at most 10 s on your clock
except fourcolors.WaitTimeout:
    result = job.stop()  # deadline reached: stop and keep the best so far

plan = previous_plan if result.solution is None else result.solution
print(result.status)    # stopped if the deadline ended the job, finished if it ended first
print(plan)             # the plan your application uses
print(result.billed_s)  # seconds billed: only the time the job ran
