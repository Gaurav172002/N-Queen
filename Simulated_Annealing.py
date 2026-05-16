"""
================================================================================
  N-Queens Problem — Simulated Annealing (SA)
================================================================================

  State representation: state[col] = row
    e.g. state = [2, 0, 3, 1] means:
         Col 0 -> Queen at row 2
         Col 1 -> Queen at row 0
         Col 2 -> Queen at row 3
         Col 3 -> Queen at row 1

  Objective: Minimize count_attacks(state) to 0

  Core idea (analogy to metallurgy):
    A molten metal cools slowly — atoms settle into a low-energy crystal
    structure.  Cool too fast and you get glass (local minimum); cool slowly
    and you get a perfect crystal (global optimum).

    SA mimics this: at high temperature T the algorithm freely accepts worse
    moves (exploration).  As T falls it becomes increasingly greedy
    (exploitation), converging on a near-optimal solution.

  Acceptance rule:
    - Better move  (delta < 0): always accept
    - Worse  move  (delta > 0): accept with probability exp(-delta / T)
      * When T is large: exp near 1 -> almost always accept -> pure random walk
      * When T is small: exp near 0 -> almost never accept -> greedy hill climb

  Cooling schedule: T <- T * cooling_rate   (exponential / geometric decay)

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
    Count attacking pairs of queens.

    state[col] = row; one queen per column by construction, so only row and
    diagonal conflicts are possible.

    For pair (c1, c2) with c1 < c2:
      - Same row      : state[c1] == state[c2]
      - Same diagonal : abs(state[c1] - state[c2]) == abs(c1 - c2)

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


# ── 2. Random neighbor generator ───────────────────────────────────────────────

def generate_random_neighbor(state: list) -> list:
    """
    Generate ONE random neighbor by moving a single queen to a different row.

    SA only needs one neighbor per iteration (unlike Hill Climbing which
    evaluates ALL n*(n-1) neighbors).  This makes each SA step O(n^2) rather
    than O(n^4), enabling many more iterations in the same time budget.

    Steps:
      1. Pick a random column c in [0, n-1]
      2. Pick a random row r in [0, n-1] \ {state[c]}
      3. Return a copy of state with state[c] set to r

    Time : O(n)  — one list copy
    Space: O(n)  — one neighbor state
    """
    n = len(state)
    neighbor = state[:]
    col = random.randint(0, n - 1)
    # Exclude the current row so the "move" is always a genuine change
    current_row = state[col]
    new_row = random.randint(0, n - 2)
    if new_row >= current_row:
        new_row += 1          # shift up to skip current_row
    neighbor[col] = new_row
    return neighbor


# ── 3. Acceptance probability ──────────────────────────────────────────────────

def accept_probability(delta: int, temperature: float) -> float:
    """
    Compute the Metropolis acceptance probability for a candidate move.

    Parameters
    ----------
    delta       : cost(neighbor) - cost(current)   [positive = worse move]
    temperature : current annealing temperature T  [must be > 0]

    Returns
    -------
    probability in (0, 1]

    Rules:
      delta <= 0  -> always accept (return 1.0)
      delta >  0  -> return exp(-delta / T)

    Intuition for uphill moves:
      - Small delta (only slightly worse) -> higher probability
      - Small T     (late in the search)  -> lower probability
      - Large T     (early exploration)   -> probability approaches 1

    This lets SA escape local minima that trap pure Hill Climbing.
    """
    if delta <= 0:
        return 1.0
    return math.exp(-delta / temperature)


# ── 4. Cooling schedule ────────────────────────────────────────────────────────

def cooling_schedule(T: float, cooling_rate: float) -> float:
    """
    Geometric (exponential) cooling: T_new = T * cooling_rate

    Properties:
      - cooling_rate close to 1.0 (e.g. 0.9999): slow cool, more exploration
        -> higher solution quality, longer runtime
      - cooling_rate far from 1.0 (e.g. 0.90): fast cool, less exploration
        -> faster but more likely to get stuck in local minima

    The schedule is called once per iteration, so the temperature after k
    iterations is T_init * cooling_rate^k.

    Common rule of thumb: choose T_init so that exp(-1/T_init) ~ 0.8
    (i.e. an average bad move is accepted ~80% of the time early on) and
    set cooling_rate so that T reaches ~0.01 by max_iterations.
    """
    return T * cooling_rate


# ── 5. Simulated Annealing solver ──────────────────────────────────────────────

def solve_n_queens_sa(
    n:             int,
    T_init:        float = None,
    cooling_rate:  float = 0.9995,
    max_iterations: int  = None,
    time_limit:    float = 300.0,
) -> dict:
    """
    Solve (or approximate) the N-Queens problem with Simulated Annealing.

    Parameters
    ----------
    n              : board size
    T_init         : initial temperature; auto-set to n if None
    cooling_rate   : multiplicative factor in (0, 1) per iteration
    max_iterations : iteration cap; auto-set to 200*n^2 if None
    time_limit     : wall-clock seconds before forced stop (default 300)

    Returns
    -------
    dict with keys:
      n, solved, best_attacks, iterations, execution_time,
      peak_memory_kib, final_temperature, solved_status,
      timeout_status, final_state, initial_attacks, cooling_rate, T_init

    Auto-tuning heuristics
    -----------------------
    T_init = n      : roughly one average-attack unit per queen, so early
                      uphill moves of size ~1 are accepted with probability
                      exp(-1/n) -> near 1 for large n  [ample exploration]
    max_iters = 200*n^2: balances coverage of the search space with runtime;
                      reduces to a manageable number for large n.
    """
    # ── Parameter defaults ─────────────────────────────────────────────────────
    if T_init is None:
        T_init = float(n)
    if max_iterations is None:
        max_iterations = 200 * n * n

    # ── Initial state: random permutation ──────────────────────────────────────
    # A permutation gives exactly one queen per row AND per column,
    # guaranteeing zero row and column conflicts.  Only diagonal conflicts
    # remain, which is a much better starting point than a purely random board.
    state = list(range(n))
    random.shuffle(state)

    current_attacks = count_attacks(state)
    initial_attacks = current_attacks

    # Track the globally best state seen (SA may wander away from it)
    best_state   = state[:]
    best_attacks = current_attacks

    T              = T_init
    T_MIN          = 1e-6          # treat as "frozen" below this threshold
    iterations     = 0
    timeout_status = False
    solved_status  = "max_iterations_reached"

    tracemalloc.start()
    t0 = time.time()

    # ── Main annealing loop ────────────────────────────────────────────────────
    for _ in range(max_iterations):

        # ── Stop conditions ────────────────────────────────────────────────────
        if current_attacks == 0:
            solved_status = "solved"
            break

        if T < T_MIN:
            solved_status = "temperature_frozen"
            break

        if time.time() - t0 >= time_limit:
            timeout_status = True
            solved_status  = "timeout"
            break

        # ── Generate and evaluate one random neighbor ──────────────────────────
        neighbor         = generate_random_neighbor(state)
        neighbor_attacks = count_attacks(neighbor)
        delta            = neighbor_attacks - current_attacks

        # ── Metropolis acceptance criterion ────────────────────────────────────
        if accept_probability(delta, T) >= random.random():
            state           = neighbor
            current_attacks = neighbor_attacks

            # Update global best (even if we later wander to a worse state)
            if current_attacks < best_attacks:
                best_attacks = current_attacks
                best_state   = state[:]

        # ── Cool down ──────────────────────────────────────────────────────────
        T = cooling_schedule(T, cooling_rate)
        iterations += 1

    # ── Final check (in case the best was found mid-run) ───────────────────────
    if best_attacks == 0 and solved_status not in ("solved",):
        solved_status = "solved"

    # ── Collect metrics ────────────────────────────────────────────────────────
    exec_time = time.time() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "n"                : n,
        "solved"           : best_attacks == 0,
        "best_attacks"     : best_attacks,
        "initial_attacks"  : initial_attacks,
        "iterations"       : iterations,
        "execution_time"   : exec_time,
        "peak_memory_kib"  : peak_bytes / 1024,
        "final_temperature": T,
        "solved_status"    : solved_status,
        "timeout_status"   : timeout_status,
        "final_state"      : best_state,
        "cooling_rate"     : cooling_rate,
        "T_init"           : T_init,
    }


# ── 6. Board printer ───────────────────────────────────────────────────────────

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


# ── 7. Results table ───────────────────────────────────────────────────────────

def print_results_table(results: list) -> None:
    """Formatted fixed-width summary table."""
    headers = ["N", "Status", "Time (s)", "Iterations", "Mem (KiB)", "Attacks", "Init Atk", "Final T"]
    widths  = [6, 24, 10, 12, 10, 8, 9, 12]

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
            r["iterations"],
            f"{r['peak_memory_kib']:.2f}",
            r["best_attacks"],
            r["initial_attacks"],
            f"{r['final_temperature']:.2e}",
        ]))
    print(divider)


# ── 8. Entry point ─────────────────────────────────────────────────────────────

def main():
    sys.setrecursionlimit(10_000)
    random.seed(0)   # remove for non-deterministic runs

    test_sizes   = [10, 30, 50, 100, 200, 500]
    COOLING_RATE = 0.9995
    TIME_LIMIT   = 300       # seconds

    print("=" * 75)
    print("  N-Queens — Simulated Annealing")
    print(f"  cooling_rate={COOLING_RATE}   time_limit={TIME_LIMIT}s")
    print("=" * 75)

    all_results = []

    for n in test_sizes:
        print(f"\n  Running N = {n} ...", end=" ", flush=True)
        result = solve_n_queens_sa(
            n,
            cooling_rate=COOLING_RATE,
            time_limit=TIME_LIMIT,
        )
        all_results.append(result)

        tag = "[SOLVED]" if result["solved"] else f"[{result['solved_status'].upper()}]"
        print(
            f"{tag}  attacks={result['best_attacks']}  "
            f"iters={result['iterations']:,}  "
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

1. Uphill Moves — escaping local minima
   --------------------------------------
   Hill Climbing is a strict local search: it NEVER accepts a state worse
   than the current one.  This means it freezes the moment it reaches a
   local minimum (a state better than all immediate neighbors but not the
   global optimum).

   SA solves this with the Metropolis criterion:
     P(accept worse move) = exp(-delta / T)

   Early in the run T is large, so even large uphill moves are accepted
   with significant probability — the algorithm behaves like a random walk
   and can cross "valleys" in the cost landscape.  As T drops, the
   acceptance window narrows and SA settles into a promising region.

2. Exploration vs. Exploitation
   --------------------------------
   These are the two competing pressures in any heuristic search:

   Exploration (high T)
     - Accept bad moves freely
     - Wander broadly across the search space
     - Avoids premature commitment to a suboptimal region
     - Risk: wastes time if the good region is never revisited

   Exploitation (low T)
     - Reject most bad moves
     - Refine the current solution greedily
     - Risk: converges to a local minimum if switched on too soon

   The cooling schedule mediates the trade-off:
     - Slow cooling (rate -> 1.0) : more exploration, longer runtime,
       higher chance of finding the global optimum
     - Fast cooling (rate << 1.0) : quick exploitation, faster but noisier

   A well-tuned SA run starts at ~80% acceptance of bad moves and ends
   below 1%, giving both breadth and depth.

3. SA vs. Hill Climbing on N-Queens
   ------------------------------------
   | Property              | Hill Climbing       | Simulated Annealing     |
   |-----------------------|---------------------|-------------------------|
   | Neighbors per step    | ALL n*(n-1)         | ONE random              |
   | Step cost             | O(n^4)              | O(n^2)                  |
   | Iterations possible   | Few                 | Many (100 000+)         |
   | Escapes local minima  | Never               | Yes (probabilistically) |
   | Solution quality      | Often stuck         | Near-optimal or exact   |
   | Tuning required       | None                | T_init, cooling_rate    |

   For N <= 50, a well-seeded Hill Climbing run may solve the board faster
   because it evaluates all neighbors and always takes the steepest descent.
   For N >= 100, SA dominates: more iterations per second + escape ability
   combine to find solutions that Hill Climbing simply cannot reach.

4. Remaining challenges
   -----------------------
   - SA still has no guarantee of finding the global optimum in finite time.
   - Cooling too fast (e.g. rate=0.90) causes the same local-minimum traps
     as Hill Climbing, just at a later stage.
   - For very large N (>= 500) even O(n^2) per step times 200*n^2 iterations
     approaches the 300-second wall.  Min-Conflicts local search sidesteps
     this by O(1) neighbor evaluation and solves N = 1 000 000 in seconds.
================================================================================
""")


if __name__ == "__main__":
    main()