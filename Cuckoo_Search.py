import math
import random


# 1. Define the Problem
def objective_function(position):
    """2D Ackley function to minimize. Global minimum is 0 at (0, 0)."""
    x, y = position
    part1 = -20.0 * math.exp(-0.2 * math.sqrt(0.5 * (x**2 + y**2)))
    part2 = -math.exp(0.5 * (math.cos(2 * math.pi * x) + math.cos(2 * math.pi * y)))
    return part1 + part2 + math.e + 20.0


# 2. Initialize Parameters
NUM_NESTS = 25          # Population size (number of host nests)
DIMENSIONS = 2          # Number of variables (x, y)
ITERATIONS = 100        # Maximum number of generations
PA = 0.25               # Probability of host bird discovering an alien egg (0 < pa < 1)
ALPHA = 0.01            # Step size scaling factor for Lévy flights
BETA = 1.5              # Lévy exponent (1 < beta <= 2)
BOUNDS = (-5.0, 5.0)    # Search space boundaries [min, max]


def levy_flight(beta, dimensions):
    """Generates a Lévy flight step vector using Mantegna's algorithm."""
    numerator = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    denominator = (
        math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    )
    sigma_u = (numerator / denominator) ** (1 / beta)

    steps = []
    for _ in range(dimensions):
        u = random.gauss(0, sigma_u)
        v = random.gauss(0, 1.0)
        step = u / (abs(v) ** (1 / beta))
        steps.append(step)
    return steps


def clamp(position, bounds):
    """Keeps candidate coordinates within the allowed search boundaries."""
    return [max(bounds[0], min(bounds[1], val)) for val in position]


# 3. Initialize Population
def initialize_nests(num_nests, dimensions, bounds):
    return [
        [random.uniform(bounds[0], bounds[1]) for _ in range(dimensions)]
        for _ in range(num_nests)
    ]


def run_cuckoo_search():
    nests = initialize_nests(NUM_NESTS, DIMENSIONS, BOUNDS)

    # 4. Evaluate Initial Fitness
    fitness = [objective_function(nest) for nest in nests]

    best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
    best_nest = list(nests[best_idx])
    best_fitness = fitness[best_idx]

    # 7. Iterate through generations
    for iteration in range(ITERATIONS):
        # 5. Generate New Solutions via Lévy Flights
        for i in range(NUM_NESTS):
            step = levy_flight(BETA, DIMENSIONS)
            new_nest = [
                nests[i][d] + ALPHA * step[d] * (nests[i][d] - best_nest[d])
                for d in range(DIMENSIONS)
            ]
            new_nest = clamp(new_nest, BOUNDS)
            new_fitness = objective_function(new_nest)

            # Pick a random nest j to compare against
            j = random.randint(0, NUM_NESTS - 1)
            if new_fitness < fitness[j]:
                nests[j] = new_nest
                fitness[j] = new_fitness

        # 6. Abandon Worst Nests (Discovery & Replacement via Biased Random Walk)
        # Sort nests from best (lowest fitness) to worst (highest fitness)
        sorted_indices = sorted(range(NUM_NESTS), key=lambda i: fitness[i])
        num_abandon = int(PA * NUM_NESTS)

        for idx in sorted_indices[-num_abandon:]:
            if random.random() < PA:
                # Replace with a new solution generated via random walk between two random nests
                r1, r2 = random.sample(range(NUM_NESTS), 2)
                step_size = random.random()
                new_nest = [
                    nests[idx][d] + step_size * (nests[r1][d] - nests[r2][d])
                    for d in range(DIMENSIONS)
                ]
                nests[idx] = clamp(new_nest, BOUNDS)
                fitness[idx] = objective_function(nests[idx])

        # Track the overall best solution
        current_best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = list(nests[current_best_idx])

        # Optional: Print progress every 20 iterations
        if (iteration + 1) % 20 == 0 or iteration == 0:
            coords = ", ".join(f"{val:.4f}" for val in best_nest)
            print(
                f"Iteration {iteration + 1:3d} | Best Nest: ({coords}) |"
                f" Min f(x, y): {best_fitness:.6f}"
            )

    return best_nest, best_fitness


# 8. Output the Best Solution
if __name__ == "__main__":
    optimal_pos, min_val = run_cuckoo_search()
    print("-" * 60)
    print(f"Optimal Solution Found: x = {optimal_pos[0]:.6f}, y = {optimal_pos[1]:.6f}")
    print(f"Minimum Function Value: f(x, y) = {min_val:.6f}")
