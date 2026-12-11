# Establish a classical reference before spending QPU time: Step three, compare with the published showcase
# https://4colors-research.com/explore/selecting-quantum-optimization-experiments/

import fourcolors


def read_graph(path):
    n, edges = 0, []
    for line in open(path):
        parts = line.split()
        if parts and parts[0] == "p":    # p edge <vertices> <edges>
            n = int(parts[2])
        # e <u> <v>, vertices numbered from 1
        elif parts and parts[0] == "e":
            edges.append((int(parts[1]) - 1, int(parts[2]) - 1))
    return n, edges


for name in ["gen200_p0-9_44", "brock400-1"]:
    n, edges = read_graph(f"{name}.gph")
    Q = {(i, j): 2 for i, j in edges}  # penalty 2 on each edge
    # reward 1 per chosen vertex
    result = fourcolors.qubo.solve(Q, time_limit_s=1, linear=[-1] * n)
    if result.solution is None:
        raise RuntimeError(
            f"No solution for {name}: {result.status}, {result.reason}"
        )
    chosen = {i for i, x in enumerate(result.solution) if x == 1}
    # the graph, its vertices and edges
    print(name, n, len(edges))
    # 0: no edge inside the set
    print(sum(i in chosen and j in chosen for i, j in edges))
    # the size of the independent set found
    print(len(chosen))
