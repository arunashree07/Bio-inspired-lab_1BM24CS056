
import random
import math
import numpy as np

FUNCTIONS = {
    '+': (lambda x, y: x + y, 2),
    '-': (lambda x, y: x - y, 2),
    '*': (lambda x, y: x * y, 2),
    'sin': (lambda x: math.sin(x), 1),
    'cos': (lambda x: math.cos(x), 1)
}

class Node:
    def __init__(self, symbol):
        self.symbol = symbol
        self.children = []

def decode_k_expression(chromosome, terminals):
    """Decodes a linear GEP chromosome into an Expression Tree (Karva notation)."""
    root = Node(chromosome[0])
    queue = [root]
    idx = 1

    while queue and idx < len(chromosome):
        current = queue.pop(0)
        if current.symbol in FUNCTIONS:
            arity = FUNCTIONS[current.symbol][1]
            for _ in range(arity):
                if idx < len(chromosome):
                    child = Node(chromosome[idx])
                    current.children.append(child)
                    queue.append(child)
                    idx += 1
    return root

def evaluate_tree(node, x_vec):
    """Evaluates the decoded Expression Tree against an N-dimensional input vector."""
    if node.symbol in FUNCTIONS:
        func, arity = FUNCTIONS[node.symbol]
        args = [evaluate_tree(child, x_vec) for child in node.children]
        while len(args) < arity:
            args.append(0.0)
        try:
            res = func(*args)
            return res if math.isfinite(res) else 1e6
        except (OverflowError, ValueError):
            return 1e6
    elif node.symbol.startswith('x'):
        dim_idx = int(node.symbol[1:])
        return x_vec[dim_idx]
    else:
        return float(node.symbol)

class DynamicGEP:
    def __init__(self, dims, pop_size=60, head_len=8, num_genes=4, max_gens=150):
        self.dims = dims
        self.pop_size = pop_size
        self.head_len = head_len
        self.max_arity = max(v[1] for v in FUNCTIONS.values())
        self.tail_len = head_len * (self.max_arity - 1) + 1
        self.gene_len = self.head_len + self.tail_len
        self.num_genes = num_genes
        self.max_gens = max_gens

        self.terminals = [f'x{i}' for i in range(dims)] + ['1.0', '-1.0', '0.5', '2.0']
        self.func_symbols = list(FUNCTIONS.keys())

    def create_gene(self):
        head = [random.choice(self.func_symbols + self.terminals) for _ in range(self.head_len)]
        tail = [random.choice(self.terminals) for _ in range(self.tail_len)]
        return head + tail

    def create_individual(self):
        return [self.create_gene() for _ in range(self.num_genes)]

    def evaluate_individual(self, ind, X_samples, y_true):
        """Evaluates multi-gene chromosome (linked by addition) using MSE."""
        trees = [decode_k_expression(gene, self.terminals) for gene in ind]
        total_sq_error = 0.0
        for x_vec, target in zip(X_samples, y_true):
            pred = sum(evaluate_tree(t, x_vec) for t in trees)
            err = pred - target
            total_sq_error += min(err * err, 1e12)
        return total_sq_error / len(X_samples)

    def dynamic_mutation_rate(self, fitness_values, base_rate=0.05):
        """
        DGEP-M: Dynamically adjusts mutation rate based on population fitness diversity.
        Low diversity triggers higher mutation to escape local optima.
        """
        mean_fit = np.mean(fitness_values)
        std_fit = np.std(fitness_values)
        diversity_ratio = std_fit / (mean_fit + 1e-9)

        if diversity_ratio < 0.05:  
            return min(0.35, base_rate * 4.0)
        elif diversity_ratio > 0.5:  
            return max(0.01, base_rate * 0.5)
        return base_rate

    def mutate(self, ind, mut_rate):
        new_ind = []
        for gene in ind:
            new_gene = gene[:]
            for i in range(self.gene_len):
                if random.random() < mut_rate:
                    if i < self.head_len:
                        new_gene[i] = random.choice(self.func_symbols + self.terminals)
                    else:
                        new_gene[i] = random.choice(self.terminals)
            new_ind.append(new_gene)
        return new_ind

    def crossover(self, parent1, parent2):
        """One-point gene-level recombination."""
        pt = random.randint(1, self.num_genes - 1)
        return parent1[:pt] + parent2[pt:], parent2[:pt] + parent1[pt:]

    def adaptive_regeneration(self, population, fitness_values, regen_fraction=0.15):
        """
        DGEP-R: Replaces the worst-performing fraction of the population with
        fresh chromosomes when diversity drops.
        """
        num_replace = int(self.pop_size * regen_fraction)
        sorted_indices = np.argsort(fitness_values)
        for idx in sorted_indices[-num_replace:]:
            population[idx] = self.create_individual()
        return population

    def fit(self, X_samples, y_true):
        population = [self.create_individual() for _ in range(self.pop_size)]
        best_ind = None
        best_fit = float('inf')

        for gen in range(self.max_gens):
            fitness_values = [self.evaluate_individual(ind, X_samples, y_true) for ind in population]

            min_idx = int(np.argmin(fitness_values))
            if fitness_values[min_idx] < best_fit:
                best_fit = fitness_values[min_idx]
                best_ind = population[min_idx]

            mut_rate = self.dynamic_mutation_rate(fitness_values)
            population = self.adaptive_regeneration(population, fitness_values)

            next_pop = [best_ind]
            while len(next_pop) < self.pop_size:
                p1 = population[min(random.sample(range(self.pop_size), 3), key=lambda i: fitness_values[i])]
                p2 = population[min(random.sample(range(self.pop_size), 3), key=lambda i: fitness_values[i])]

                c1, c2 = self.crossover(p1, p2)
                next_pop.append(self.mutate(c1, mut_rate))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self.mutate(c2, mut_rate))

            population = next_pop

            if gen % 25 == 0 or gen == self.max_gens - 1:
                print(f"Gen {gen:03d} | Best MSE: {best_fit:.6f} | Dynamic Mut Rate: {mut_rate:.3f}")

        return best_ind, best_fit

if __name__ == "__main__":
    np.random.seed(42)
    random.seed(42)

    DIMENSIONS = 30
    NUM_SAMPLES = 100
    X_data = np.random.uniform(-2.0, 2.0, size=(NUM_SAMPLES, DIMENSIONS))
    y_data = (X_data[:, 0] ** 2) + np.sin(X_data[:, 5]) + (X_data[:, 12] * X_data[:, 25]) - X_data[:, 29]

    print(f"Running Dynamic GEP on {DIMENSIONS}-Dimensional Optimization Problem...")
    dgep = DynamicGEP(dims=DIMENSIONS, pop_size=80, head_len=6, num_genes=4, max_gens=150)
    best_model, final_mse = dgep.fit(X_data, y_data)
    print(f"\nOptimization Complete. Final Best MSE: {final_mse:.6f}")
