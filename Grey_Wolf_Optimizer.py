import random


# 1. Define the Problem
def objective_function(position):
    """2D Sphere function to minimize. Global minimum is 0 at (0, 0)."""
    return sum(x**2 for x in position)


# 2. Initialize Parameters
NUM_WOLVES = 30         # Population size (pack size)
DIMENSIONS = 2          # Number of variables (x, y)
ITERATIONS = 100        # Maximum number of iterations
BOUNDS = (-10.0, 10.0)  # Search space limits [min, max]


# 3. Initialize Population
def initialize_pack(num_wolves, dimensions, bounds):
    return [
        [random.uniform(bounds[0], bounds[1]) for _ in range(dimensions)]
        for _ in range(num_wolves)
    ]


def clamp(position, bounds):
    """Keeps wolf coordinates within the search boundaries."""
    return [max(bounds[0], min(bounds[1], val)) for val in position]


def run_gwo():
    wolves = initialize_pack(NUM_WOLVES, DIMENSIONS, BOUNDS)

    # Initialize Alpha, Beta, and Delta wolves (top 3 best solutions)
    alpha_pos = [0.0] * DIMENSIONS
    alpha_score = float("inf")

    beta_pos = [0.0] * DIMENSIONS
    beta_score = float("inf")

    delta_pos = [0.0] * DIMENSIONS
    delta_score = float("inf")

    # 6. Iterate through generations
    for iteration in range(ITERATIONS):
        # 4. Evaluate Fitness & Update Social Hierarchy
        for i in range(NUM_WOLVES):
            wolves[i] = clamp(wolves[i], BOUNDS)
            fitness = objective_function(wolves[i])

            # Update Alpha (best), Beta (second best), and Delta (third best)
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, list(beta_pos)
                beta_score, beta_pos = alpha_score, list(alpha_pos)
                alpha_score, alpha_pos = fitness, list(wolves[i])
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, list(beta_pos)
                beta_score, beta_pos = fitness, list(wolves[i])
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, list(wolves[i])

        # Parameter 'a' decreases linearly from 2 to 0 over iterations
        # Controls the transition from exploration (|A| > 1) to exploitation (|A| < 1)
        a = 2.0 - iteration * (2.0 / ITERATIONS)

        # 5. Update Positions of all Omega wolves
        for i in range(NUM_WOLVES):
            for d in range(DIMENSIONS):
                # Influence from Alpha wolf
                r1, r2 = random.random(), random.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                # Influence from Beta wolf
                r1, r2 = random.random(), random.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                # Influence from Delta wolf
                r1, r2 = random.random(), random.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                # Average the three estimated positions
                wolves[i][d] = (X1 + X2 + X3) / 3.0

        # Optional: Print progress every 20 iterations
        if (iteration + 1) % 20 == 0 or iteration == 0:
            coords = ", ".join(f"{val:.4f}" for val in alpha_pos)
            print(
                f"Iteration {iteration + 1:3d} | Alpha Position: ({coords}) |"
                f" Min f(x, y): {alpha_score:.6f}"
            )

    return alpha_pos, alpha_score


# 7. Output the Best Solution
if __name__ == "__main__":
    best_pos, min_val = run_gwo()
    print("-" * 60)
    print(f"Optimal Position Found: x = {best_pos[0]:.6f}, y = {best_pos[1]:.6f}")
    print(f"Minimum Function Value: f(x, y) = {min_val:.6f}")
