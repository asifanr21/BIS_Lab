import random


# 1. Define the Problem
def objective_function(phenotype):
    """2D Himmelblau's function to minimize. Global minimum is 0."""
    x, y = phenotype
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


# 2. Initialize Parameters
POP_SIZE = 50               # Number of chromosomes in the population
NUM_GENES = 2               # Number of genes per chromosome (one for x, one for y)
GENE_LENGTH = 12            # Number of codons (bits) per gene
GENERATIONS = 100           # Maximum number of generations
CROSSOVER_RATE = 0.8        # Probability of two-point / gene crossover
MUTATION_RATE = 0.05        # Per-codon mutation probability
TRANSPOSITION_RATE = 0.1    # Probability of moving a short genetic sequence (IS element)
BOUNDS = (-5.0, 5.0)        # Phenotype variable boundaries [min, max]


# 3. Initialize Population (Genotype: Binary Codon Sequences)
def create_chromosome(num_genes, gene_length):
    """Creates a fixed-length linear chromosome composed of multiple genes."""
    total_length = num_genes * gene_length
    return [random.randint(0, 1) for _ in range(total_length)]


def initialize_population(pop_size, num_genes, gene_length):
    return [create_chromosome(num_genes, gene_length) for _ in range(pop_size)]


# 8. Gene Expression (Genotype -> Phenotype Translation)
def express_genes(chromosome, num_genes, gene_length, bounds):
    """
    Translates a linear genetic sequence into functional variables (phenotype):
    - Splits the chromosome into individual genes.
    - Reads the Open Reading Frame (ORF) starting after a 'start' marker (first '1')
      or uses the coding region to decode a real-valued protein parameter.
    """
    phenotype = []
    low, high = bounds

    for g in range(num_genes):
        start_idx = g * gene_length
        gene = chromosome[start_idx : start_idx + gene_length]

        # Transcription: Locate Open Reading Frame (ORF) from the first expressed codon ('1')
        # Non-coding trailing/leading regions act as neutral genetic buffers
        if 1 in gene:
            orf_start = gene.index(1)
            coding_region = gene[orf_start:]
        else:
            coding_region = [0]

        # Translation: Decode expressed codons into a continuous parameter in [low, high]
        max_val = (2 ** len(coding_region)) - 1
        raw_val = 0
        for bit in coding_region:
            raw_val = (raw_val << 1) | bit

        scaled_val = low + (raw_val / max(1, max_val)) * (high - low)
        phenotype.append(scaled_val)

    return phenotype


# 4. Evaluate Fitness
def evaluate_population(population):
    fitness_scores = []
    phenotypes = []
    for chrom in population:
        pheno = express_genes(chrom, NUM_GENES, GENE_LENGTH, BOUNDS)
        fit = objective_function(pheno)
        phenotypes.append(pheno)
        fitness_scores.append(fit)
    return phenotypes, fitness_scores


# 5. Selection (Tournament Selection)
def tournament_select(population, fitness_scores, k=3):
    candidates = random.sample(range(len(population)), k)
    best_idx = min(candidates, key=lambda idx: fitness_scores[idx])
    return list(population[best_idx])


# 6. Crossover (Two-Point Recombination)
def crossover(parent1, parent2, rate):
    if random.random() < rate:
        length = len(parent1)
        pt1, pt2 = sorted(random.sample(range(1, length), 2))
        child1 = parent1[:pt1] + parent2[pt1:pt2] + parent1[pt2:]
        child2 = parent2[:pt1] + parent1[pt1:pt2] + parent2[pt2:]
        return child1, child2
    return list(parent1), list(parent2)


# 7. Mutation & Gene Transposition
def mutate(chromosome, mut_rate, trans_rate):
    # Point mutation (codon flip)
    for i in range(len(chromosome)):
        if random.random() < mut_rate:
            chromosome[i] = 1 - chromosome[i]

    # Gene transposition: copy a short sequence to another position within a gene
    if random.random() < trans_rate:
        seq_len = random.randint(2, 4)
        src = random.randint(0, len(chromosome) - seq_len)
        dst = random.randint(0, len(chromosome) - seq_len)
        fragment = chromosome[src : src + seq_len]
        chromosome[dst : dst + seq_len] = fragment

    return chromosome


# 9. Iteration (Main Evolutionary Loop)
def run_gea():
    population = initialize_population(POP_SIZE, NUM_GENES, GENE_LENGTH)

    best_chromosome = None
    best_phenotype = None
    best_fitness = float("inf")

    for gen in range(GENERATIONS):
        # Express genes and evaluate fitness
        phenotypes, fitness_scores = evaluate_population(population)

        # Track best expressed solution
        for chrom, pheno, fit in zip(population, phenotypes, fitness_scores):
            if fit < best_fitness:
                best_fitness = fit
                best_chromosome = list(chrom)
                best_phenotype = list(pheno)

        # Elitism: preserve the top genetic sequence
        next_population = [list(best_chromosome)]

        while len(next_population) < POP_SIZE:
            p1 = tournament_select(population, fitness_scores)
            p2 = tournament_select(population, fitness_scores)

            c1, c2 = crossover(p1, p2, CROSSOVER_RATE)

            c1 = mutate(c1, MUTATION_RATE, TRANSPOSITION_RATE)
            c2 = mutate(c2, MUTATION_RATE, TRANSPOSITION_RATE)

            next_population.append(c1)
            if len(next_population) < POP_SIZE:
                next_population.append(c2)

        population = next_population

        if (gen + 1) % 20 == 0 or gen == 0:
            coords = ", ".join(f"{val:.4f}" for val in best_phenotype)
            print(
                f"Generation {gen + 1:3d} | Expressed Solution: ({coords}) |"
                f" Min f(x, y): {best_fitness:.6f}"
            )

    return best_chromosome, best_phenotype, best_fitness


# 10. Output the Best Solution
if __name__ == "__main__":
    best_dna, optimal_pos, min_val = run_gea()
    print("-" * 65)
    print(f"Best Genetic Sequence:  {''.join(map(str, best_dna))}")
    print(f"Expressed Phenotype:    x = {optimal_pos[0]:.6f}, y = {optimal_pos[1]:.6f}")
    print(f"Minimum Function Value: f(x, y) = {min_val:.6f}")
