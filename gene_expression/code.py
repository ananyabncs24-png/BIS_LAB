import operator
import random

# 1. Define Functions (Operators) and Terminals (Variables/Constants)
FUNCTIONS = {
    '+': (operator.add, 2),
    '-': (operator.sub, 2),
    '*': (operator.mul, 2),
}
TERMINALS = ['x', '1']

# GEP Structural Constants
HEAD_LEN = 3
MAX_ARITY = 2
TAIL_LEN = HEAD_LEN * (MAX_ARITY - 1) + 1  # Guarantees syntactically valid trees
GENE_LEN = HEAD_LEN + TAIL_LEN


# 2. Genotype Creation (Fixed-Length Linear String)
def create_chromosome():
    head = [
        random.choice(list(FUNCTIONS.keys()) + TERMINALS)
        for _ in range(HEAD_LEN)
    ]
    tail = [random.choice(TERMINALS) for _ in range(TAIL_LEN)]
    return head + tail


# 3. Genotype-to-Phenotype Translation (Karva Notation -> Expression Tree)
class Node:

    def __init__(self, value, children=None):
        self.value = value
        self.children = children or []

    def evaluate(self, x_val):
        if self.value in FUNCTIONS:
            func, _ = FUNCTIONS[self.value]
            args = [child.evaluate(x_val) for child in self.children]
            return func(*args)
        return x_val if self.value == 'x' else float(self.value)

    def to_string(self):
        if self.value in FUNCTIONS:
            return f'({self.children[0].to_string()} {self.value} {self.children[1].to_string()})'
        return self.value


def decode_chromosome(chromosome):
    """Translates a linear GEP string into a hierarchical Expression Tree (breadth-first)."""
    root = Node(chromosome[0])
    queue = [root]
    idx = 1

    while queue and idx < len(chromosome):
        current = queue.pop(0)
        if current.value in FUNCTIONS:
            _, arity = FUNCTIONS[current.value]
            for _ in range(arity):
                child = Node(chromosome[idx])
                current.children.append(child)
                queue.append(child)
                idx += 1
    return root


# 4. Fitness Evaluation (Symbolic Regression against target: x^2 + x)
TARGET_DATA = [(x, x**2 + x) for x in range(-5, 6)]


def calculate_fitness(chromosome):
    tree = decode_chromosome(chromosome)
    error = sum(abs(tree.evaluate(x) - y) for x, y in TARGET_DATA)
    return 1000.0 / (1.0 + error)  # Higher score = closer match


# 5. Genetic Operators (Respecting Head-Tail Boundaries)
def mutate(chromosome, rate=0.15):
    new_chromo = chromosome[:]
    for i in range(GENE_LEN):
        if random.random() < rate:
            if i < HEAD_LEN:
                # Head can contain both functions and terminals
                new_chromo[i] = random.choice(
                    list(FUNCTIONS.keys()) + TERMINALS
                )
            else:
                # Tail can ONLY contain terminals
                new_chromo[i] = random.choice(TERMINALS)
    return new_chromo


def crossover(p1, p2):
    pt = random.randint(1, GENE_LEN - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]


# 6. Main Evolutionary Loop
def run_gep(pop_size=60, generations=150):
    population = [create_chromosome() for _ in range(pop_size)]

    for gen in range(generations):
        scored = sorted(
            [(calculate_fitness(c), c) for c in population],
            key=lambda item: item[0],
            reverse=True,
        )
        best_fitness, best_chromo = scored[0]

        if best_fitness > 999.9:  # Exact formula found
            print(f'Converged at Generation {gen}!')
            break

        # Elitism: Keep top 2
        next_gen = [scored[0][1], scored[1][1]]

        # Tournament selection & reproduction
        while len(next_gen) < pop_size:
            p1 = max(random.sample(scored, 3), key=lambda item: item[0])[1]
            p2 = max(random.sample(scored, 3), key=lambda item: item[0])[1]
            c1, c2 = crossover(p1, p2)
            next_gen.extend([mutate(c1), mutate(c2)])

        population = next_gen[:pop_size]

    best_tree = decode_chromosome(best_chromo)
    print(f'Linear Genotype:  {best_chromo}')
    print(f'Evolved Formula:  {best_tree.to_string()}')
    print(f'Final Fitness:    {best_fitness:.2f}')


if __name__ == '__main__':
    run_gep()
