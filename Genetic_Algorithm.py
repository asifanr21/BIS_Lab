import math
import random


# 1. Define the Problem
def objective_function(x):
    """Function to maximize on the interval [0, 10]."""
    return x * math.sin(x) + x * math.cos(2 * x)


# 2. Initialize Parameters
POP_SIZE = 50  # Number of individuals in the population
GENERATIONS = 100  # Number of iterations
CROSSOVER_RATE = 0.8  # Probability of crossover
MUTATION_RATE = 0.1  # Probability of mutation
MUTATION_SCALE = 0.5  # Standard deviation for Gaussian mutation
BOUNDS = (0.0, 10.0)  # Search space boundaries [min, max]


# 3. Create Initial Population
def create_population(size, bounds):
    return [random.uniform(bounds[0], bounds[1]) for _ in range(size)]


# 4. Evaluate Fitness
def evaluate_fitness(population):
    # Since we are maximizing, the function output directly serves as fitness
    return [objective_function(ind) for ind in population]


# 5. Selection (Tournament Selection)
def tournament_selection(population, fitnesses, k=3):
    """Selects the best individual among k randomly chosen candidates."""
    selected_indices = random.sample(range(len(population)), k)
    best_idx = max(selected_indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


# 6. Crossover (Blend / Arithmetic Crossover)
def crossover(parent1, parent2, rate):
    if random.random() < rate:
        alpha = random.random()
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = (1 - alpha) * parent1 + alpha * parent2
        return child1, child2
    return parent1, parent2


# 7. Mutation (Gaussian Mutation)
def mutate(individual, rate, scale, bounds):
    if random.random() < rate:
        individual += random.gauss(0, scale)
        # Keep the mutated value within the allowed search boundaries
        individual = max(bounds[0], min(bounds[1], individual))
    return individual


# 8. Iteration (Main GA Loop)
def run_genetic_algorithm():
    population = create_population(POP_SIZE, BOUNDS)

    best_solution = None
    best_fitness = float("-inf")

    for gen in range(GENERATIONS):
        fitnesses = evaluate_fitness(population)

        # Track the overall best solution
        for ind, fit in zip(population, fitnesses):
            if fit > best_fitness:
                best_fitness = fit
                best_solution = ind

        next_population = []

        # Elitism: carry the single best individual directly to the next generation
        next_population.append(best_solution)

        # Generate the rest of the new population
        while len(next_population) < POP_SIZE:
            parent1 = tournament_selection(population, fitnesses)
            parent2 = tournament_selection(population, fitnesses)

            child1, child2 = crossover(parent1, parent2, CROSSOVER_RATE)

            child1 = mutate(child1, MUTATION_RATE, MUTATION_SCALE, BOUNDS)
            child2 = mutate(child2, MUTATION_RATE, MUTATION_SCALE, BOUNDS)

            next_population.append(child1)
            if len(next_population) < POP_SIZE:
                next_population.append(child2)

        population = next_population

        # Optional: Print progress every 20 generations
        if (gen + 1) % 20 == 0 or gen == 0:
            print(
                f"Generation {gen + 1:3d} | Best x: {best_solution:.4f} |"
                f" Max f(x): {best_fitness:.4f}"
            )

    return best_solution, best_fitness


# 9. Output the Best Solution
if __name__ == "__main__":
    best_x, max_val = run_genetic_algorithm()
    print("-" * 50)
    print(f"Optimal Solution Found: x = {best_x:.6f}")
    print(f"Maximum Function Value: f(x) = {max_val:.6f}")
