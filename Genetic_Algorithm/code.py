import random
!pip install deap
from deap import base, creator, tools, algorithms

# 1. Define parameters
POP_SIZE = 20
GEN = 30
CROSS_RATE = 0.8
MUT_RATE = 0.2

# 2. Define fitness function
def decode(individual):
    return int("".join(map(str, individual)), 2)

def fitness(individual):
    x = decode(individual)
    return (x**2,)

# 3. Define individual structure
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# 4. Initialize population
toolbox.register("bit", random.randint, 0, 1)

toolbox.register("individual", tools.initRepeat,
                 creator.Individual, toolbox.bit, n=5)

toolbox.register("population", tools.initRepeat,
                 list, toolbox.individual)

# 5. Register GA operations
toolbox.register("evaluate", fitness)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", tools.cxOnePoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)

# 6. Generate population
population = toolbox.population(n=POP_SIZE)

# Store the best solution
best = tools.HallOfFame(1)

# 7. Run genetic algorithm
algorithms.eaSimple(
    population,
    toolbox,
    cxpb=CROSS_RATE,
    mutpb=MUT_RATE,
    ngen=GEN,
    halloffame=best,
    verbose=False
)

# 8. Display result
print("Best chromosome:", best[0])
print("Best x:", decode(best[0]))
print("Maximum fitness:", best[0].fitness.values[0])
