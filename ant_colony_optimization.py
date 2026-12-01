import random

graph = {
    0: [1, 2],
    1: [0, 2, 3],
    2: [0, 1, 3],
    3: [1, 2]
}

distance = {
    (0, 1): 2, (0, 2): 4,
    (1, 2): 1, (1, 3): 5,
    (2, 3): 2
}

source = int(input("Enter source router: "))
destination = int(input("Enter destination router: "))

pheromone = {edge: 1.0 for edge in distance}

ants = 5
iterations = 10
evaporation = 0.5

best_path = None
best_cost = float('inf')

for i in range(iterations):
    paths = []

    for ant in range(ants):
        path = [source]
        current = source

        while current != destination:
            neighbors = [
                n for n in graph[current] if n not in path
            ]

            if not neighbors:
                break

            next_node = min(
                neighbors,
                key=lambda n: distance[
                    (min(current, n), max(current, n))
                ] / pheromone[
                    (min(current, n), max(current, n))
                ]
            )

            path.append(next_node)
            current = next_node

        if path[-1] == destination:
            paths.append(path)

    for edge in pheromone:
        pheromone[edge] *= (1 - evaporation)

    for path in paths:
        cost = sum(
            distance[(min(path[j], path[j+1]),
                      max(path[j], path[j+1]))]
            for j in range(len(path)-1)
        )

        if cost < best_cost:
            best_cost = cost
            best_path = path

        for j in range(len(path)-1):
            edge = (min(path[j], path[j+1]),
                    max(path[j], path[j+1]))
            pheromone[edge] += 1 / cost

if best_path:
    print("Best packet route:", best_path)
    print("Total network cost:", best_cost)
else:
    print("No route found!")
