import math
import random

# 1. Define the Problem (City names and their (x, y) coordinates)
CITIES = {
    "A": (0, 0),
    "B": (1, 5),
    "C": (4, 8),
    "D": (8, 9),
    "E": (10, 6),
    "F": (9, 2),
    "G": (6, 0),
    "H": (3, 2),
    "I": (5, 5),
    "J": (2, 7),
}


def euclidean_distance(coord1, coord2):
    return math.hypot(coord1[0] - coord2[0], coord1[1] - coord2[1])


# 2. Initialize Parameters
NUM_ANTS = 20  # Number of ants per iteration
ITERATIONS = 100  # Number of iterations
ALPHA = 1.0  # Importance of pheromone trail (tau)
BETA = 3.0  # Importance of heuristic visibility (1 / distance)
RHO = 0.5  # Pheromone evaporation rate (0 < rho < 1)
Q = 100.0  # Pheromone deposit constant
INITIAL_PHEROMONE = 1.0


class AntColonyTSP:

    def __init__(self, cities):
        self.city_names = list(cities.keys())
        self.num_cities = len(self.city_names)
        self.coords = [cities[name] for name in self.city_names]

        # Precompute distance matrix and heuristic matrix (1 / distance)
        self.dist_matrix = [
            [0.0] * self.num_cities for _ in range(self.num_cities)
        ]
        self.heuristic = [
            [0.0] * self.num_cities for _ in range(self.num_cities)
        ]

        for i in range(self.num_cities):
            for j in range(self.num_cities):
                if i != j:
                    dist = euclidean_distance(self.coords[i], self.coords[j])
                    self.dist_matrix[i][j] = dist
                    self.heuristic[i][j] = 1.0 / dist

        # Initialize pheromone matrix
        self.pheromones = [
            [INITIAL_PHEROMONE] * self.num_cities for _ in range(self.num_cities)
        ]

    def calculate_tour_length(self, tour):
        length = 0.0
        for i in range(len(tour)):
            from_city = tour[i]
            to_city = tour[(i + 1) % len(tour)]  # Wrap around to origin city
            length += self.dist_matrix[from_city][to_city]
        return length

    # 3. Construct Solutions
    def construct_ant_tour(self):
        start_city = random.randint(0, self.num_cities - 1)
        tour = [start_city]
        unvisited = set(range(self.num_cities)) - {start_city}

        while unvisited:
            current_city = tour[-1]
            probabilities = []
            total_desirability = 0.0

            # Calculate transition probability for each unvisited city
            for next_city in unvisited:
                tau = self.pheromones[current_city][next_city] ** ALPHA
                eta = self.heuristic[current_city][next_city] ** BETA
                desirability = tau * eta
                probabilities.append((next_city, desirability))
                total_desirability += desirability

            # Roulette wheel selection
            pick = random.uniform(0, total_desirability)
            cumulative = 0.0
            chosen_city = None
            for city, prob in probabilities:
                cumulative += prob
                if cumulative >= pick:
                    chosen_city = city
                    break

            tour.append(chosen_city)
            unvisited.remove(chosen_city)

        return tour

    # 4. Update Pheromones
    def update_pheromones(self, all_tours):
        # Evaporation
        for i in range(self.num_cities):
            for j in range(self.num_cities):
                self.pheromones[i][j] *= 1.0 - RHO

        # Deposition (shorter tours deposit more pheromone)
        for tour, length in all_tours:
            deposit = Q / length
            for i in range(self.num_cities):
                from_city = tour[i]
                to_city = tour[(i + 1) % self.num_cities]
                self.pheromones[from_city][to_city] += deposit
                self.pheromones[to_city][from_city] += deposit  # Symmetric TSP

    # 5. Iterate
    def solve(self):
        best_tour = None
        best_length = float("inf")

        for iteration in range(ITERATIONS):
            all_tours = []

            for _ in range(NUM_ANTS):
                tour = self.construct_ant_tour()
                length = self.calculate_tour_length(tour)
                all_tours.append((tour, length))

                if length < best_length:
                    best_length = length
                    best_tour = tour

            self.update_pheromones(all_tours)

            if (iteration + 1) % 20 == 0 or iteration == 0:
                route_str = " -> ".join(self.city_names[i] for i in best_tour)
                print(
                    f"Iteration {iteration + 1:3d} | Best Distance:"
                    f" {best_length:.4f} | Route: {route_str} ->"
                    f" {self.city_names[best_tour[0]]}"
                )

        return [self.city_names[i] for i in best_tour], best_length


# 6. Output the Best Solution
if __name__ == "__main__":
    aco = AntColonyTSP(CITIES)
    best_route, min_distance = aco.solve()
    print("-" * 70)
    print(f"Shortest Route Found: {' -> '.join(best_route)} -> {best_route[0]}")
    print(f"Total Tour Distance:  {min_distance:.4f}")
