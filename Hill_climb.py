"""
===============================================================================
    N-Queens Problem — Optimized Greedy Hill Climbing
===============================================================================

Optimizations over naive implementation:
----------------------------------------
1. DOES NOT store all neighbors in memory
   -> evaluates neighbors one-by-one

2. Much lower memory usage
   -> O(n) instead of O(n^3)

3. Faster execution
   -> avoids massive neighbor list generation

4. Suitable for:
   N = 10, 30, 50, 100, 200, 500

State Representation:
---------------------
state[col] = row

Example:
state = [2, 0, 3, 1]

Means:
Column 0 -> Row 2
Column 1 -> Row 0
Column 2 -> Row 3
Column 3 -> Row 1

===============================================================================
"""

import random
import time
import tracemalloc
import sys


# =============================================================================
# COUNT ATTACKS
# =============================================================================
def count_attacks(state):
    """
    Count attacking queen pairs.

    Time Complexity:
        O(n^2)
    """

    n = len(state)
    attacks = 0

    for c1 in range(n):

        for c2 in range(c1 + 1, n):

            r1 = state[c1]
            r2 = state[c2]

            # Same row
            if r1 == r2:
                attacks += 1

            # Same diagonal
            elif abs(r1 - r2) == abs(c1 - c2):
                attacks += 1

    return attacks


# =============================================================================
# FIND BEST NEIGHBOR (OPTIMIZED)
# =============================================================================
def find_best_neighbor(state):
    """
    Evaluate neighbors ONE-BY-ONE instead of storing all.

    This avoids huge memory explosion.

    Returns:
        best_state
        best_attacks
    """

    n = len(state)

    current_attacks = count_attacks(state)

    best_state = state[:]
    best_attacks = current_attacks

    # Try moving each queen
    for col in range(n):

        original_row = state[col]

        for row in range(n):

            if row == original_row:
                continue

            # Create neighbor
            neighbor = state[:]
            neighbor[col] = row

            attacks = count_attacks(neighbor)

            # Strictly better neighbor
            if attacks < best_attacks:

                best_attacks = attacks
                best_state = neighbor

    return best_state, best_attacks


# =============================================================================
# HILL CLIMBING
# =============================================================================
def hill_climbing(n, max_iterations=10000, time_limit=300):

    """
    Greedy Hill Climbing for N-Queens.

    Stops when:
    - Solution found
    - Local minimum reached
    - Max iterations exceeded
    - Time limit exceeded
    """

    # -------------------------------------------------------------------------
    # Initial random state
    # -------------------------------------------------------------------------
    state = list(range(n))
    random.shuffle(state)

    current_attacks = count_attacks(state)

    # -------------------------------------------------------------------------
    # Performance tracking
    # -------------------------------------------------------------------------
    tracemalloc.start()

    start_time = time.time()

    iterations = 0
    timeout_status = False
    solved_status = "local_minimum"

    # -------------------------------------------------------------------------
    # Main Loop
    # -------------------------------------------------------------------------
    while iterations < max_iterations:

        # ---------------------------------------------------------------------
        # Time limit check
        # ---------------------------------------------------------------------
        if time.time() - start_time >= time_limit:

            timeout_status = True
            solved_status = "timeout"
            break

        # ---------------------------------------------------------------------
        # Solution found
        # ---------------------------------------------------------------------
        if current_attacks == 0:

            solved_status = "solved"
            break

        # ---------------------------------------------------------------------
        # Find best neighbor
        # ---------------------------------------------------------------------
        best_state, best_attacks = find_best_neighbor(state)

        # ---------------------------------------------------------------------
        # Greedy move
        # ---------------------------------------------------------------------
        if best_attacks < current_attacks:

            state = best_state
            current_attacks = best_attacks

        else:
            # Local minimum
            solved_status = "local_minimum"
            break

        iterations += 1

    # -------------------------------------------------------------------------
    # Max iteration termination
    # -------------------------------------------------------------------------
    if iterations >= max_iterations and current_attacks != 0:
        solved_status = "max_iterations_reached"

    # -------------------------------------------------------------------------
    # End tracking
    # -------------------------------------------------------------------------
    execution_time = time.time() - start_time

    current_mem, peak_mem = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    return {
        "n": n,
        "solved": current_attacks == 0,
        "best_attacks": current_attacks,
        "iterations": iterations,
        "execution_time": execution_time,
        "peak_memory_kib": peak_mem / 1024,
        "solved_status": solved_status,
        "timeout_status": timeout_status,
        "final_state": state
    }


# =============================================================================
# PRINT BOARD
# =============================================================================
def print_board(state):

    n = len(state)

    separator = "+" + "---+" * n

    print(separator)

    for row in range(n):

        line = "|"

        for col in range(n):

            if state[col] == row:
                line += " Q |"
            else:
                line += " . |"

        print(line)
        print(separator)


# =============================================================================
# RESULTS TABLE
# =============================================================================
def print_results_table(results):

    print("\n" + "=" * 90)

    print(f"{'N':<8}"
          f"{'Status':<25}"
          f"{'Time(s)':<15}"
          f"{'Iterations':<15}"
          f"{'Memory(KiB)':<15}"
          f"{'Attacks':<10}")

    print("=" * 90)

    for r in results:

        print(f"{r['n']:<8}"
              f"{r['solved_status']:<25}"
              f"{r['execution_time']:<15.4f}"
              f"{r['iterations']:<15}"
              f"{r['peak_memory_kib']:<15.2f}"
              f"{r['best_attacks']:<10}")

    print("=" * 90)


# =============================================================================
# MAIN
# =============================================================================
def main():

    sys.setrecursionlimit(10000)

    random.seed(42)

    test_sizes = [10, 30, 50, 100, 200, 500]

    MAX_ITERATIONS = 10000
    TIME_LIMIT = 300

    print("=" * 70)
    print("   N-Queens — Optimized Greedy Hill Climbing")
    print(f"   max_iterations={MAX_ITERATIONS}")
    print(f"   time_limit={TIME_LIMIT}s")
    print("=" * 70)

    results = []

    for n in test_sizes:

        print(f"\nRunning N = {n} ...", end=" ", flush=True)

        result = hill_climbing(
            n=n,
            max_iterations=MAX_ITERATIONS,
            time_limit=TIME_LIMIT
        )

        results.append(result)

        tag = "[SOLVED]" if result["solved"] else f"[{result['solved_status'].upper()}]"

        print(
            f"{tag}  "
            f"attacks={result['best_attacks']}  "
            f"iters={result['iterations']}  "
            f"time={result['execution_time']:.4f}s  "
            f"mem={result['peak_memory_kib']:.2f} KiB"
        )

        # Print board only for small solved cases
        if result["solved"] and n <= 20:

            print(f"\nBoard for N = {n}")

            print_board(result["final_state"])

            print(f"\nState Array:")
            print(result["final_state"])

    # -------------------------------------------------------------------------
    # Final Results
    # -------------------------------------------------------------------------
    print_results_table(results)

    # -------------------------------------------------------------------------
    # Analysis
    # -------------------------------------------------------------------------
    print("""
===============================================================================
ANALYSIS
===============================================================================

1. Memory Optimization
----------------------
The optimized implementation evaluates neighboring states one at a time
instead of storing all neighbors simultaneously. This reduces memory
complexity dramatically from O(n^3) to approximately O(n).

2. Local Minima Problem
-----------------------
Hill Climbing only accepts strictly better states. Once the algorithm
reaches a configuration where no neighboring move improves the attack
count, the search terminates even if the board is not solved.

3. Scalability
--------------
Compared to exhaustive DFS search, Hill Climbing scales much better for
large N because it explores only local neighboring states instead of an
entire search tree.

4. Weakness
-----------
Although fast, Hill Climbing frequently gets trapped in local minima.
This is the major limitation of greedy local search methods.

5. Practical Improvements
-------------------------
Common improvements include:
- Random Restarts
- Simulated Annealing
- Min-Conflicts Heuristic
- Genetic Algorithms

===============================================================================
""")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()