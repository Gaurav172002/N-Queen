"""
================================================================================
  N-Queens Problem — Genetic Algorithm (GA)
================================================================================

  State representation: state[col] = row
    e.g. state = [2, 0, 3, 1] means:
         Col 0 -> Queen at row 2
         Col 1 -> Queen at row 0
         Col 2 -> Queen at row 3
         Col 3 -> Queen at row 1

  Objective: Evolve a population of board configurations until one individual
             has 0 attacking pairs (perfect fitness).

  Biological analogy:
    Each board = an individual chromosome.
    Each column's row value = a gene.
    Attack count = inverse fitness (fewer attacks = more fit).
    Fitter individuals survive and reproduce more often.
    Crossover combines two parents' gene sequences.
    Mutation introduces random variation to avoid stagnation.

  Why GA over Hill Climbing / SA?
    - Operates on a POPULATION rather than a single state → explores many
      regions of the search space in parallel.
    - Crossover can combine partial solutions from different parents in ways
      that neither parent could reach alone.
    - Mutation prevents the population from converging prematurely to a
      suboptimal region (genetic diversity).

  Complexity per generation: O(P * n^2)
    where P = population size, n = board size.
    Full run: O(G * P * n^2) where G = number of generations.

================================================================================
"""

import time
import math
import random
import tracemalloc
import sys


# ── 1. Attack counter ──────────────────────────────────────────────────────────

def count_attacks(state: list) -> int:
    """
    Count attacking queen pairs in a board.

    state[col] = row; exactly one queen per column by construction, so only
    row and diagonal conflicts are possible.

    For every unique pair (c1, c2) with c1 < c2:
      - Same row      : state[c1] == state[c2]
      - Same diagonal : abs(state[c1]-state[c2]) == abs(c1-c2)

    Time : O(n^2)
    Space: O(1)
    """
    n = len(state)
    attacks = 0
    for c1 in range(n):
        for c2 in range(c1 + 1, n):
            r1, r2 = state[c1], state[c2]
            if r1 == r2 or abs(r1 - r2) == abs(c1 - c2):
                attacks += 1
    return attacks


# ── 2. Fitness function ────────────────────────────────────────────────────────

def fitness(state: list) -> int:
    """
    Fitness = max_possible_attacks - count_attacks(state)

    Maximum attacking pairs for n queens = C(n, 2) = n*(n-1)//2
    (every pair attacks every other pair in the worst case).

    A solved board (0 attacks) achieves the maximum fitness of n*(n-1)//2.
    A completely conflicted board scores 0.

    Using this formulation lets us treat GA as a MAXIMISATION problem,
    which matches standard selection operators (prefer higher fitness).

    Time : O(n^2)
    """
    n = len(state)
    max_attacks = n * (n - 1) // 2
    return max_attacks - count_attacks(state)


# ── 3. Population initialiser ──────────────────────────────────────────────────

def initialize_population(pop_size: int, n: int) -> list:
    """
    Create pop_size random board configurations.

    Each individual is a list of length n where state[col] is a random row
    in [0, n-1].  We do NOT enforce permutations here (unlike SA/HC) so
    that crossover can freely mix genes without breaking a constraint.
    Diagonal conflicts are resolved by selection pressure over generations.

    Time : O(pop_size * n)
    Space: O(pop_size * n)
    """
    population = []
    for _ in range(pop_size):
        individual = [random.randint(0, n - 1) for _ in range(n)]
        population.append(individual)
    return population


# ── 4. Selection ───────────────────────────────────────────────────────────────

def selection(population: list, fitnesses: list, tournament_size: int = 5) -> list:
    """
    Tournament selection: randomly sample `tournament_size` individuals from
    the population and return the one with the highest fitness.

    Why tournament over roulette wheel?
      - Roulette (fitness-proportionate) can collapse when one super-fit
        individual dominates (fitness variance problem).
      - Tournament applies consistent selection pressure regardless of the
        absolute fitness scale, and is O(k) vs O(P) for roulette.
      - Tournament size k controls pressure: k=2 is gentle, k=10 is strong.

    Parameters
    ----------
    population      : list of individuals
    fitnesses       : pre-computed fitness for each individual (same order)
    tournament_size : number of contestants per tournament

    Returns the winning individual (a copy).

    Time : O(tournament_size)
    """
    contestants_idx = random.sample(range(len(population)), tournament_size)
    winner_idx = max(contestants_idx, key=lambda i: fitnesses[i])
    return population[winner_idx][:]


# ── 5. Crossover ───────────────────────────────────────────────────────────────

def crossover(parent1: list, parent2: list) -> tuple:
    """
    Single-point crossover.

    A random cut-point k is chosen uniformly in [1, n-2].
    Child 1 = parent1[:k] + parent2[k:]
    Child 2 = parent2[:k] + parent1[k:]

    This recombines genetic material from two parents:
      - Genes to the left of k come from one parent.
      - Genes to the right come from the other.

    Role of crossover in GA:
      Crossover is the primary search operator.  If one parent has solved
      the left half of the board and another has solved the right half,
      crossover can combine both partial solutions into a single child —
      something neither Hill Climbing nor SA can do, since they work on
      one state at a time.  This is GA's key advantage for combinatorial
      problems with decomposable structure.

    Edge case: if n == 1 there is no valid cut-point; return copies.

    Time : O(n)
    """
    n = len(parent1)
    if n <= 1:
        return parent1[:], parent2[:]
    k = random.randint(1, n - 1)
    child1 = parent1[:k] + parent2[k:]
    child2 = parent2[:k] + parent1[k:]
    return child1, child2


# ── 6. Mutation ────────────────────────────────────────────────────────────────

def mutate(state: list, mutation_rate: float) -> list:
    """
    Per-gene bit-flip mutation.

    For each column (gene), with probability `mutation_rate`, replace the
    queen's row with a new random row in [0, n-1].

    Role of mutation in GA:
      Crossover can only recombine genes already present in the population.
      If every individual shares the same value at column c, crossover can
      never change it — the population is said to have lost diversity at
      that locus.  Mutation reintroduces variation, acting as the algorithm's
      insurance against premature convergence.

      Mutation rate trade-off:
        - Too low  (< 0.01): population converges, diversity lost early.
        - Too high (> 0.20): offspring are nearly random; GA degrades to a
          random search and good solutions are destroyed as fast as they form.
        - Sweet spot: ~0.01–0.05 for most combinatorial problems.

    Returns a new (mutated) individual; the original is not modified.

    Time : O(n)
    """
    n = len(state)
    mutant = state[:]
    for col in range(n):
        if random.random() < mutation_rate:
            mutant[col] = random.randint(0, n - 1)
    return mutant


# ── 7. Genetic Algorithm solver ────────────────────────────────────────────────

def genetic_algorithm(
    n:               int,
    population_size: int   = 100,
    mutation_rate:   float = 0.05,
    max_generations: int   = 10_000,
    time_limit:      float = 300.0,
    elitism_count:   int   = 2,
    tournament_size: int   = 5,
) -> dict:
    """
    Genetic Algorithm for the N-Queens problem.

    Parameters
    ----------
    n               : board size
    population_size : number of individuals per generation
    mutation_rate   : per-gene mutation probability
    max_generations : hard cap on generational iterations
    time_limit      : wall-clock seconds before forced stop
    elitism_count   : number of top individuals copied unchanged each generation
    tournament_size : contestants per tournament selection round

    Returns
    -------
    dict with:
      n, solved, best_attacks, best_fitness, max_fitness,
      generations, execution_time, peak_memory_kib,
      solved_status, timeout_status, final_state,
      population_size, mutation_rate

    Elitism:
      The top `elitism_count` individuals are carried into the next generation
      without modification.  This guarantees the best solution found is never
      lost due to genetic drift — a simple but powerful safeguard.

    Population evolution (one generation):
      1. Compute fitness for every individual            O(P * n^2)
      2. Carry elite individuals to next gen             O(E * n)
      3. Fill remaining slots via selection + crossover  O(P * k)
      4. Apply mutation to non-elite offspring           O(P * n)
      Total per generation: O(P * n^2)

    Time : O(G * P * n^2)  worst case
    Space: O(P * n)        — the population
    """
    max_fitness = n * (n - 1) // 2          # perfect fitness value

    # ── Initialise ─────────────────────────────────────────────────────────────
    population = initialize_population(population_size, n)

    best_individual = None
    best_attacks    = math.inf
    best_fit        = -1
    generations     = 0
    timeout_status  = False
    solved_status   = "max_generations_reached"

    tracemalloc.start()
    t0 = time.time()

    # ── Generational loop ──────────────────────────────────────────────────────
    for gen in range(max_generations):

        # ── Time-limit check ───────────────────────────────────────────────────
        if time.time() - t0 >= time_limit:
            timeout_status = True
            solved_status  = "timeout"
            break

        # ── Evaluate fitness for every individual ──────────────────────────────
        fitnesses = [fitness(ind) for ind in population]

        # ── Track global best ──────────────────────────────────────────────────
        gen_best_idx = max(range(population_size), key=lambda i: fitnesses[i])
        gen_best_fit = fitnesses[gen_best_idx]

        if gen_best_fit > best_fit:
            best_fit        = gen_best_fit
            best_individual = population[gen_best_idx][:]
            best_attacks    = max_fitness - best_fit

        # ── Termination: perfect solution ──────────────────────────────────────
        if best_attacks == 0:
            solved_status = "solved"
            generations   = gen + 1
            break

        # ── Build next generation ──────────────────────────────────────────────
        # Sort by fitness descending for elitism
        sorted_idx  = sorted(range(population_size),
                             key=lambda i: fitnesses[i], reverse=True)
        next_gen    = [population[i][:] for i in sorted_idx[:elitism_count]]

        # Fill the rest via selection, crossover, mutation
        while len(next_gen) < population_size:
            p1 = selection(population, fitnesses, tournament_size)
            p2 = selection(population, fitnesses, tournament_size)
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)
            next_gen.append(c1)
            if len(next_gen) < population_size:
                next_gen.append(c2)

        population  = next_gen
        generations = gen + 1

    else:
        # Loop finished naturally (max_generations exhausted)
        solved_status = "max_generations_reached"

    # ── Collect metrics ────────────────────────────────────────────────────────
    exec_time = time.time() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Safeguard: if best_individual is still None (population_size=0), handle
    if best_individual is None:
        best_individual = population[0] if population else [0] * n
        best_attacks    = count_attacks(best_individual)
        best_fit        = max_fitness - best_attacks

    return {
        "n"               : n,
        "solved"          : best_attacks == 0,
        "best_attacks"    : best_attacks,
        "best_fitness"    : best_fit,
        "max_fitness"     : max_fitness,
        "generations"     : generations,
        "execution_time"  : exec_time,
        "peak_memory_kib" : peak_bytes / 1024,
        "solved_status"   : solved_status,
        "timeout_status"  : timeout_status,
        "final_state"     : best_individual,
        "population_size" : population_size,
        "mutation_rate"   : mutation_rate,
    }


# ── 8. Board printer ───────────────────────────────────────────────────────────

def print_board(state: list) -> None:
    """
    ASCII chessboard.  state[col] = row.
    Q = queen, . = empty.  Only called for small N.
    """
    n = len(state)
    sep = "+" + ("---+" * n)
    print(sep)
    for row in range(n):
        line = "|"
        for col in range(n):
            line += " Q |" if state[col] == row else " . |"
        print(line)
        print(sep)
    print()


# ── 9. Results table ───────────────────────────────────────────────────────────

def print_results_table(results: list) -> None:
    """Formatted fixed-width summary table for all experiment results."""
    headers = ["N", "Status", "Time (s)", "Generations", "Mem (KiB)",
               "Attacks", "Fitness", "Max Fit"]
    widths  = [6, 26, 10, 13, 10, 8, 8, 8]

    def row_str(cells):
        return " | ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    divider = "-" * (sum(widths) + 3 * (len(widths) - 1))
    print("\n" + divider)
    print(row_str(headers))
    print(divider)
    for r in results:
        print(row_str([
            r["n"],
            r["solved_status"],
            f"{r['execution_time']:.4f}",
            f"{r['generations']:,}",
            f"{r['peak_memory_kib']:.2f}",
            r["best_attacks"],
            r["best_fitness"],
            r["max_fitness"],
        ]))
    print(divider)


# ── 10. Entry point ────────────────────────────────────────────────────────────

def main():
    sys.setrecursionlimit(10_000)
    random.seed(7)    # remove for non-deterministic runs

    test_sizes      = [10, 30, 50, 100, 200, 500]
    POPULATION_SIZE = 150
    MUTATION_RATE   = 0.05
    MAX_GENERATIONS = 10_000
    TIME_LIMIT      = 300       # seconds

    print("=" * 78)
    print("  N-Queens — Genetic Algorithm")
    print(f"  pop_size={POPULATION_SIZE}  mutation_rate={MUTATION_RATE}"
          f"  max_gen={MAX_GENERATIONS:,}  time_limit={TIME_LIMIT}s")
    print("=" * 78)

    all_results = []

    for n in test_sizes:
        print(f"\n  Evolving N = {n} ...", end=" ", flush=True)
        result = genetic_algorithm(
            n,
            population_size = POPULATION_SIZE,
            mutation_rate   = MUTATION_RATE,
            max_generations = MAX_GENERATIONS,
            time_limit      = TIME_LIMIT,
        )
        all_results.append(result)

        tag = "[SOLVED]" if result["solved"] else f"[{result['solved_status'].upper()}]"
        print(
            f"{tag}  attacks={result['best_attacks']}  "
            f"fit={result['best_fitness']}/{result['max_fitness']}  "
            f"gen={result['generations']:,}  "
            f"time={result['execution_time']:.4f}s  "
            f"mem={result['peak_memory_kib']:.1f} KiB"
        )

        if result["solved"] and n <= 20:
            print(f"\n  Board for N={n}:")
            print_board(result["final_state"])
            print(f"  Placement (state[col]=row): {result['final_state']}")

    print_results_table(all_results)

    print("""
================================================================================
  Analysis
================================================================================

1. Population Evolution
   ----------------------
   Unlike single-state methods (Hill Climbing, SA), GA maintains a POPULATION
   of P candidate solutions simultaneously.  Each generation:

     a) Fitness evaluation  — rank every individual by attack count
     b) Selection           — fitter individuals are chosen more often as parents
     c) Crossover           — two parents exchange gene segments, producing
                              children that inherit traits from both
     d) Mutation            — random gene changes maintain diversity
     e) Elitism             — the top-k individuals survive unchanged, so
                              the best solution found is never overwritten

   Over many generations, the average fitness of the population rises as
   better gene combinations are discovered and propagated.

2. Role of Crossover
   -------------------
   Crossover is GA's most distinctive operator and its primary source of
   search power.  Single-point crossover splits two parent boards at a random
   column k and swaps their tails:

     Parent 1:  [2, 4, 1 | 3, 0, 5]
     Parent 2:  [0, 3, 5 | 1, 4, 2]
                          ^ k=3
     Child 1:   [2, 4, 1, 1, 4, 2]
     Child 2:   [0, 3, 5, 3, 0, 5]

   If Parent 1 has solved columns 0-2 (no conflicts there) and Parent 2 has
   solved columns 3-5, Child 1 may inherit both solutions simultaneously —
   a combination that neither parent nor any single-state move could produce.
   This "building-block hypothesis" is what gives GA its power on problems
   with decomposable or near-decomposable structure.

3. Role of Mutation
   ------------------
   Crossover alone cannot introduce gene values absent from the population.
   If all individuals share the same row value at some column, no amount of
   crossover will change it.  Mutation:
     - Restores genetic diversity lost through selection drift
     - Allows exploration of regions crossover cannot reach
     - Prevents premature convergence to local optima

   The mutation rate trade-off:
     Too low  (< 0.01) -> diversity collapses; population stagnates
     Too high (> 0.20) -> offspring are near-random; GA degrades to
                          random search and destroys good solutions

4. Scalability Comparison
   -------------------------
   | Method          | Per-step cost | Parallelism | Escapes minima |
   |-----------------|---------------|-------------|----------------|
   | DFS Backtrack   | O(n)          | None        | N/A (complete) |
   | Hill Climbing   | O(n^4)        | None        | Never          |
   | Simul. Anneal.  | O(n^2)        | None        | Probabilistic  |
   | Genetic Alg.    | O(P * n^2)    | P solutions | Yes (crossover)|

   - GA costs more per generation than SA (factor P), but explores P regions
     simultaneously, which often compensates for small-to-medium N.
   - For very large N (>= 200), O(P * n^2) per generation becomes expensive
     even with a modest population, and the 300-second limit is hit before
     enough generations elapse for evolution to converge.
   - The practical sweet spot for this GA implementation is N = 10-100.
     Beyond that, Min-Conflicts local search (O(n) per repair step) is the
     method of choice, solving N = 1,000,000 in seconds.

5. Common GA enhancements for large N
   -------------------------------------
   - Order crossover (OX): preserves permutation constraints (no repeated rows)
   - Adaptive mutation rate: increase mutation when diversity drops
   - Island model: run multiple independent subpopulations, occasionally
     migrate best individuals between islands to balance exploration/exploitation
   - Parallel evaluation: fitness() calls are independent and embarrassingly
     parallelisable across CPU cores (multiprocessing.Pool)
================================================================================
""")


if __name__ == "__main__":
    main()