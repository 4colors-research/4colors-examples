# How to measure whether a quantum circuit returns useful answers: Step 6, score the shots with an interval
# https://4colors-research.com/explore/measuring-quantum-output-quality/

from math import sqrt


def wilson(k, shots, z=1.96):
    """95% Wilson interval for k successes in `shots` independent shots."""
    p = k / shots
    center = p + z * z / (2 * shots)
    half = z * sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots))
    return (center - half) / (1 + z * z / shots), (center + half) / (
        1 + z * z / shots
    )


for name, k in [("4colors", 571), ("Qiskit level 3", 182)]:
    low, high = wilson(k, 4000)
    print(name, k / 4000, low, high)  # compiler, success rate, 95% interval
