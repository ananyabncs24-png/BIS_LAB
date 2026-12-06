import random

INF = float('inf')

graph = [
    [0, 4, 2, INF, INF, INF],
    [4, 0, 1, 5, INF, INF],
    [2, 1, 0, 8, 10, INF],
    [INF, 5, 8, 0, 2, 6],
    [INF, INF, 10, 2, 0, 3],
    [INF, INF, INF, 6, 3, 0]
]

n = len(graph)
src = 0
dest = 5

particles = 20
iterations = 30

w = 0.3
c1 = 0.4
c2 = 0.5


# Generate a random valid path
def random_path(src, dest):
    path = [src]

    def dfs(node):
        if node == dest:
            return True

        neighbors = [
            i for i in range(n)
            if graph[node][i] != INF and i not in path
        ]

        random.shuffle(neighbors)

        for i in neighbors:
            path.append(i)

            if dfs(i):
                return True

            path.pop()

        return False

    if dfs(src):
        return path

    return None


# Calculate total path cost
def fitness(path):
    cost = 0

    for i in range(len(path) - 1):
        cost += graph[path[i]][path[i+1]]

    return cost


# Move towards a better path
def move(path, best):
    common = list(set(path[1:-1]) & set(best[1:-1]))

    if not common:
        return path

    node = random.choice(common)

    i = path.index(node)
    j = best.index(node)

    new_path = path[:i] + best[j:]

    if len(new_path) == len(set(new_path)):
        return new_path

    return path


# Randomly modify a path
def perturb(path):
    if len(path) <= 2:
        return path

    i = random.randint(1, len(path) - 2)

    new_path = path[:i] + random_path(path[i], dest)

    if len(new_path) == len(set(new_path)):
        return new_path

    return path


# Initialize particles
pos = [random_path(src, dest) for _ in range(particles)]

if pos[0] is None:
    raise ValueError("No valid route exists")

pbest = [p.copy() for p in pos]

gbest = min(pbest, key=fitness).copy()


# PSO algorithm
for t in range(iterations):
    for i in range(particles):

        # Inertia
        if random.random() < w:
            pos[i] = perturb(pos[i])

        # Move towards personal best
        if random.random() < c1:
            pos[i] = move(pos[i], pbest[i])

        # Move towards global best
        if random.random() < c2:
            pos[i] = move(pos[i], gbest)

        # Update personal best
        if fitness(pos[i]) < fitness(pbest[i]):
            pbest[i] = pos[i].copy()

    # Update global best
    gbest = min(pbest, key=fitness).copy()


print("Best path:", gbest)
print("Minimum cost:", fitness(gbest))
