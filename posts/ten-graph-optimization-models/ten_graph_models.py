# Ten graph optimization models with exact constraints: Set up once, then the ten models
# https://4colors-research.com/explore/ten-graph-optimization-models/

# --- post block 1 ---
import itertools
import fourcolors

n = 12
edges = [(i, (i + 1) % n) for i in range(n)] + [(0, 6), (1, 7), (2, 9), (3, 8), (4, 10), (5, 11), (0, 3)]
neighbors = {v: set() for v in range(n)}
for u, v in edges:
    neighbors[u].add(v)
    neighbors[v].add(u)


def solve(model):
    result = fourcolors.qubo.solve(model, time_limit_s=1, seed=1)
    if result.solution is None:  # reason["code"] is "no_feasible_found": not a proof that none exists
        raise RuntimeError(result.reason)
    return result


def enumerate_optimum(model, sense):  # exact model value over all 2**n assignments
    values = [model.energy(x) for x in itertools.product((0, 1), repeat=n) if model.feasible(x)]
    return max(values) if sense == "max" else min(values)


print(n, len(edges))  # vertices and edges of the example graph

# --- post block 2 ---
degree = [len(neighbors[v]) for v in range(n)]
cut = {(u, v): -2 for u, v in edges}  # with the degrees as linear terms: 1 for every edge cut
model = fourcolors.qubo.to_model(cut, degree, sense="max", n=n)

result = solve(model)
side = result.solution
print(sum(side[u] != side[v] for u, v in edges), result.objective)  # edges cut, recounted; the objective
print(enumerate_optimum(model, "max"))  # the largest cut of this graph

# --- post block 3 ---
model = fourcolors.qubo.to_model(cut, degree, n=n)  # the same cut, minimized
model.add_constraint({v: 1 for v in range(n)}, lo=n // 2, hi=n // 2)  # six vertices on side 1

result = solve(model)
side = result.solution
print(sum(side) == n // 2)  # True: the two sides are equal
print(sum(side[u] != side[v] for u, v in edges), result.objective)  # edges cut, recounted; the objective
print(enumerate_optimum(model, "min"))  # the smallest balanced cut

# --- post block 4 ---
model = fourcolors.qubo.to_model({}, [1] * n, sense="max", n=n)  # count the chosen vertices
for u, v in edges:
    model.add_constraint({u: 1, v: 1}, hi=1)  # not both ends of an edge

result = solve(model)
chosen = {v for v in range(n) if result.solution[v]}
print(all(not (u in chosen and v in chosen) for u, v in edges))  # True: no edge inside the set
print(len(chosen), result.objective, enumerate_optimum(model, "max"))  # size, objective, largest possible

# --- post block 5 ---
model = fourcolors.qubo.to_model({}, [1] * n, n=n)  # count the chosen vertices, minimized
for u, v in edges:
    model.add_constraint({u: 1, v: 1}, lo=1)  # at least one end of every edge

result = solve(model)
chosen = {v for v in range(n) if result.solution[v]}
print(all(u in chosen or v in chosen for u, v in edges))  # True: every edge covered
print(len(chosen), result.objective, enumerate_optimum(model, "min"))  # size, objective, smallest possible

# --- post block 6 ---
non_edges = [(u, v) for u, v in itertools.combinations(range(n), 2) if v not in neighbors[u]]
model = fourcolors.qubo.to_model({}, [1] * n, sense="max", n=n)
for u, v in non_edges:
    model.add_constraint({u: 1, v: 1}, hi=1)  # not both ends of a non-edge

result = solve(model)
chosen = sorted(v for v in range(n) if result.solution[v])
print(all(v in neighbors[u] for u, v in itertools.combinations(chosen, 2)))  # True: every pair is an edge
print(len(chosen), result.objective, enumerate_optimum(model, "max"))  # size, objective, largest possible

# --- post block 7 ---
model = fourcolors.qubo.to_model({}, [1] * n, n=n)
for v in range(n):
    model.add_constraint({u: 1 for u in neighbors[v] | {v}}, lo=1)  # v or a neighbor chosen

result = solve(model)
chosen = {v for v in range(n) if result.solution[v]}
print(all(chosen & (neighbors[v] | {v}) for v in range(n)))  # True: every vertex dominated
print(len(chosen), result.objective, enumerate_optimum(model, "min"))  # size, objective, smallest possible

# --- post block 8 ---
colors = 3


def var(v, c):  # vertex v has color c
    return v * colors + c


clashes = {(var(u, c), var(v, c)): 1 for u, v in edges for c in range(colors)}
model = fourcolors.qubo.to_model(clashes, n=n * colors)
for v in range(n):
    model.add_constraint({var(v, c): 1 for c in range(colors)}, lo=1, hi=1)  # one color per vertex

result = solve(model)
color = [[c for c in range(colors) if result.solution[var(v, c)]] for v in range(n)]
print(all(len(c) == 1 for c in color))  # True: one color per vertex
print(sum(color[u] == color[v] for u, v in edges), result.objective)  # clashing edges, recounted; the objective

# --- post block 9 ---
weight = [1 + (u + v) % 3 for u, v in edges]
model = fourcolors.qubo.to_model({}, weight, sense="max", n=len(edges))
for v in range(n):
    model.add_constraint({k: 1 for k, e in enumerate(edges) if v in e}, hi=1)  # one chosen edge at v

result = solve(model)
chosen = [k for k in range(len(edges)) if result.solution[k]]
ends = [v for k in chosen for v in edges[k]]
print(len(ends) == len(set(ends)))  # True: no vertex in two chosen edges
print(sum(weight[k] for k in chosen), result.objective)  # weight, recounted; the objective

# --- post block 10 ---
model = fourcolors.qubo.to_model({}, [1] * len(edges), n=len(edges))  # count chosen edges
for v in range(n):
    model.add_constraint({k: 1 for k, e in enumerate(edges) if v in e}, hi=1)  # a matching
for u, v in edges:
    model.add_constraint({k: 1 for k, e in enumerate(edges) if u in e or v in e}, lo=1)  # nothing to add

result = solve(model)
chosen = [edges[k] for k in range(len(edges)) if result.solution[k]]
matched = {v for e in chosen for v in e}
print(len(matched) == 2 * len(chosen))  # True: a matching
print(all(u in matched or v in matched for u, v in edges))  # True: no edge can be added
print(len(chosen), result.objective)  # edges chosen, recounted; the objective

# --- post block 11 ---
cities = [0, 2, 5, 7, 9]
k = len(cities)


def hops(source):  # breadth-first search: edges on a shortest path from source
    dist, queue = {source: 0}, [source]
    for v in queue:
        for w in neighbors[v] - dist.keys():
            dist[w] = dist[v] + 1
            queue.append(w)
    return dist


def pos(i, t):  # city i at position t
    return i * k + t


def length(tour):  # closed tour length on the original distances
    return sum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


d = [[hops(a)[b] for b in cities] for a in cities]
steps = {(pos(i, t), pos(j, (t + 1) % k)): d[i][j] for t in range(k) for i in range(k) for j in range(k) if i != j}
model = fourcolors.qubo.to_model(steps, n=k * k)
for i in range(k):
    model.add_constraint({pos(i, t): 1 for t in range(k)}, lo=1, hi=1)  # city i in one position
for t in range(k):
    model.add_constraint({pos(i, t): 1 for i in range(k)}, lo=1, hi=1)  # position t holds one city

result = solve(model)
tour = [i for t in range(k) for i in range(k) if result.solution[pos(i, t)]]
print(sorted(tour) == list(range(k)), [cities[i] for i in tour])  # True: each city once; the visit order
print(length(tour), result.objective)  # tour length, recomputed; the objective
print(min(length([0, *p]) for p in itertools.permutations(range(1, k))))  # shortest tour, by enumeration
