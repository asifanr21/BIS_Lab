import math
import random


# 1. Define the Problem
def objective_function(position):
    """2D Rastrigin function to minimize. Global minimum is 0 at (0, 0)."""
    x, y = position
    return (
        20
        + (x**2 - 10 * math.cos(2 * math.pi * x))
        + (y**2 - 10 * math.cos(2 * math.pi * y))
    )


# 2. Initialize Parameters
NUM_PARTICLES = 40  # Swarm size
DIMENSIONS = 2  # Number of variables (x, y)
ITERATIONS = 100  # Maximum number of iterations
W = 0.7  # Inertia weight (momentum)
C1 = 1.5  # Cognitive coefficient (personal best weight)
C2 = 1.5  # Social coefficient (global best weight)
BOUNDS = (-5.12, 5.12)  # Search space limits [min, max]


# 3. Initialize Particles
class Particle:

    def __init__(self, dimensions, bounds):
        self.position = [
            random.uniform(bounds[0], bounds[1]) for _ in range(dimensions)
        ]
        self.velocity = [random.uniform(-1.0, 1.0) for _ in range(dimensions)]

        # Personal best starts at the initial position
        self.best_position = list(self.position)
        self.best_fitness = float("inf")


def run_pso():
    swarm = [Particle(DIMENSIONS, BOUNDS) for _ in range(NUM_PARTICLES)]

    global_best_position = None
    global_best_fitness = float("inf")

    # 6. Iterate through generations
    for iteration in range(ITERATIONS):
        for particle in swarm:
            # 4. Evaluate Fitness
            fitness = objective_function(particle.position)

            # Update Personal Best (pBest)
            if fitness < particle.best_fitness:
                particle.best_fitness = fitness
                particle.best_position = list(particle.position)

            # Update Global Best (gBest)
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_position = list(particle.position)

        # 5. Update Velocities and Positions
        for particle in swarm:
            for d in range(DIMENSIONS):
                r1 = random.random()
                r2 = random.random()

                # Velocity components
                inertia = W * particle.velocity[d]
                cognitive = (
                    C1 * r1 * (particle.best_position[d] - particle.position[d])
                )
                social = (
                    C2 * r2 * (global_best_position[d] - particle.position[d])
                )

                # Update velocity and position
                particle.velocity[d] = inertia + cognitive + social
                particle.position[d] += particle.velocity[d]

                # Clamp position to stay within search boundaries
                if particle.position[d] < BOUNDS[0]:
                    particle.position[d] = BOUNDS[0]
                    particle.velocity[d] *= -0.5  # Dampen bounce off wall
                elif particle.position[d] > BOUNDS[1]:
                    particle.position[d] = BOUNDS[1]
                    particle.velocity[d] *= -0.5

        # Optional: Print progress every 20 iterations
        if (iteration + 1) % 20 == 0 or iteration == 0:
            coords = ", ".join(f"{val:.4f}" for val in global_best_position)
            print(
                f"Iteration {iteration + 1:3d} | Best Position: ({coords}) |"
                f" Min f(x, y): {global_best_fitness:.6f}"
            )

    return global_best_position, global_best_fitness


# 7. Output the Best Solution
if __name__ == "__main__":
    best_pos, min_val = run_pso()
    print("-" * 60)
    print(f"Optimal Position Found: x = {best_pos[0]:.6f}, y = {best_pos[1]:.6f}")
    print(f"Minimum Function Value: f(x, y) = {min_val:.6f}")
