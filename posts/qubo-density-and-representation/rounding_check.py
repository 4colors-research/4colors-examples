# When QUBO density matters more than variable count: Step five, change the representation, then score on the original
# https://4colors-research.com/insights/qubo-density-and-representation/

from itertools import product
import fourcolors

def best_states(a, b, c):  # the states with the lowest a*x + b*y + c*x*y
    model = fourcolors.qubo.to_model({(0, 1): c}, linear=[a, b])
    energy = {state: model.energy(list(state)) for state in product((0, 1), repeat=2)}
    return [state for state, e in energy.items() if e == min(energy.values())]

a, b, c = -1, -0.04, 0.06
print(best_states(a, b, c))                                # the optimum of the original model
print(best_states(*(round(v, 1) for v in (a, b, c))))      # after rounding to tenths: unchanged
print(best_states(*(round(v / 2, 1) for v in (a, b, c))))  # after halving, then rounding: a tie
