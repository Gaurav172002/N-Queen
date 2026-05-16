"""
================================================================================
N-Queens Problem — Exhaustive Search via Recursive DFS Backtracking
================================================================================

STATE REPRESENTATION
  state[row] = column
  Example: state = [0, 2, 4, 1]  means queens at (row=0,col=0), (row=1,col=2),
                                                   (row=2,col=4), (row=3,col=1)

ALGORITHM OVERVIEW
  Queens are placed one row at a time (top to bottom).
  At each row every column (0 … n-1) is tried in order.
  A placement is accepted only when is_safe() returns True.
  If no column works the algorithm backtracks to the previous row and tries
  the next column there — hence "backtracking".

COMPLEXITY
  Worst-case time  : O(n!)  — the search tree has n branches at depth 0,
                              (n-1) at depth 1, …, giving n! leaves.
  Space            : O(n)   — the recursion stack is at most n frames deep
                              (one per row); the state array is O(n).
  Backtracking prunes invalid branches early, which is why small N is fast,
  but for large N (100+) the exponential growth makes pure DFS impractical.
================================================================================
"""

import time
import tracemalloc
import sys

# Raise Python's recursion limit so large N doesn't hit the default cap (1000).
# Each DFS frame is shallow (local variables only), so this is safe in practice.
sys.setrecursionlimit(100_000)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  SAFETY CHECK
# ═══════════════════════════════════════════════════════════════════════════════

def is_safe(state: list, row: int, col: int) -> bool:
    """
    Return True if placing a queen at (row, col) does not attack any queen
    already placed in rows 0 … row-1.

    Checks three attack vectors:
      • Same column      : state[r] == col
      • Left  diagonal   : state[r] == col - (row - r)
      • Right diagonal   : state[r] == col + (row - r)

    Row attacks are impossible because we place exactly one queen per row.

    Time complexity : O(row) — one pass over previously placed queens.
    Space complexity: O(1)   — no auxiliary data structures.
    """
    for r in range(row):
        distance = row - r                      # rows between r and current row
        if (state[r] == col                     # same column
                or state[r] == col - distance   # left diagonal
                or state[r] == col + distance): # right diagonal
            return False
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  RECURSIVE DFS SOLVER
# ═══════════════════════════════════════════════════════════════════════════════

def solve_dfs(state: list, row: int, n: int,
              start_time: float, time_limit: float) -> bool:
    """
    Recursively place queens row by row using depth-first backtracking.

    Parameters
    ----------
    state      : working solution array (mutated in place)
    row        : current row being filled (0-indexed)
    n          : board size
    start_time : time.time() snapshot taken before the search began
    time_limit : maximum allowed wall-clock seconds

    Returns True when a complete valid placement is found, False otherwise
    (including when the time limit is exceeded).

    Why DFS becomes impractical for large N
    ────────────────────────────────────────
    Even with aggressive pruning the effective branching factor exceeds 1 for
    large boards.  The number of nodes visited grows faster than any polynomial
    in n.  For n ≥ ~80 the first solution lies so deep in a subtree that
    billions of is_safe() calls are needed, making wall-clock time exceed any
    reasonable limit on commodity hardware.
    """
    # ── Time-limit guard ──────────────────────────────────────────────────────
    # Checked at every recursive call so we escape as soon as the budget is up.
    if time.time() - start_time >= time_limit:
        return False

    # ── Base case ─────────────────────────────────────────────────────────────
    if row == n:
        return True   # all n queens placed without conflict → solution found

    # ── Recursive case ────────────────────────────────────────────────────────
    for col in range(n):
        if is_safe(state, row, col):
            state[row] = col                            # tentative placement
            if solve_dfs(state, row + 1, n,             # recurse on next row
                         start_time, time_limit):
                return True
            state[row] = -1                             # undo → backtrack

    return False   # no column worked for this row → signal caller to backtrack


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  BOARD PRINTER
# ═══════════════════════════════════════════════════════════════════════════════

def print_board(state: list) -> None:
    """
    Render the chessboard to stdout.
    'Q' marks a queen; '.' marks an empty cell.
    Only called for small N (≤ 20) to keep output manageable.
    """
    n = len(state)
    border = "+" + ("---+" * n)
    print(border)
    for row in range(n):
        cells = ""
        for col in range(n):
            cells += " Q |" if state[row] == col else " . |"
        print("|" + cells)
        print(border)
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  EXPERIMENT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(n: int, time_limit: float = 300.0) -> dict:
    """
    Solve the N-Queens problem and collect performance metrics.

    Parameters
    ----------
    n          : board size
    time_limit : maximum allowed seconds before the run is aborted

    Returns
    -------
    dict with keys:
      n              – board size
      solved_status  – 'solved' | 'unsolvable' | 'timeout'
      timeout_status – True if the run was cut short by the time limit
      execution_time – elapsed wall-clock seconds
      peak_memory    – peak memory usage in bytes (from tracemalloc)
      final_state    – list[int] solution or None
    """
    state = [-1] * n      # initialise empty board

    # ── Start memory and time tracking ───────────────────────────────────────
    tracemalloc.start()
    start_time = time.time()

    solved        = False
    timed_out     = False
    solved_status = "unsolvable"

    try:
        solved = solve_dfs(state, 0, n, start_time, time_limit)

        elapsed = time.time() - start_time

        if solved:
            solved_status = "solved"
        elif elapsed >= time_limit:
            # solve_dfs returned False because the clock ran out, not because
            # the problem is truly unsolvable.
            timed_out     = True
            solved_status = "timeout"
        # else: genuinely unsolvable for this N (only N=2 and N=3 in practice)

    except RecursionError:
        # Safety net: sys.setrecursionlimit is generous, but catch it anyway.
        timed_out     = True
        solved_status = "timeout (recursion limit)"

    # ── Stop tracking ─────────────────────────────────────────────────────────
    execution_time          = time.time() - start_time
    _, peak_memory          = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "n"             : n,
        "solved_status" : solved_status,
        "timeout_status": timed_out,
        "execution_time": execution_time,
        "peak_memory"   : peak_memory,                  # bytes
        "final_state"   : state if solved else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def print_results_table(results: list) -> None:
    """Print a formatted summary table for all experiment results."""
    col_widths = {
        "n"      : 6,
        "status" : 30,
        "timeout": 9,
        "time"   : 14,
        "mem"    : 16,
    }
    header = (
        f"{'N':>{col_widths['n']}} | "
        f"{'Status':<{col_widths['status']}} | "
        f"{'Timeout':^{col_widths['timeout']}} | "
        f"{'Time (s)':>{col_widths['time']}} | "
        f"{'Peak Mem (KB)':>{col_widths['mem']}}"
    )
    divider = "-" * len(header)

    print("\n" + divider)
    print(header)
    print(divider)

    for r in results:
        timeout_flag = "YES" if r["timeout_status"] else "no"
        mem_kb       = r["peak_memory"] / 1024
        print(
            f"{r['n']:>{col_widths['n']}} | "
            f"{r['solved_status']:<{col_widths['status']}} | "
            f"{timeout_flag:^{col_widths['timeout']}} | "
            f"{r['execution_time']:>{col_widths['time']}.6f} | "
            f"{mem_kb:>{col_widths['mem']}.3f}"
        )

    print(divider)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    TIME_LIMIT  = 300        # seconds per run (as required)
    TEST_SIZES  = [10, 30, 50, 100, 200, 500]
    BOARD_LIMIT = 20         # print chessboard only for N <= this value

    print("=" * 70)
    print("  N-Queens — Exhaustive DFS Backtracking Experiment")
    print(f"  Time limit per run : {TIME_LIMIT} seconds")
    print(f"  Board printed for  : N <= {BOARD_LIMIT}")
    print("=" * 70)

    all_results = []

    for n in TEST_SIZES:
        print(f"\n[N={n}] Solving ...", end=" ", flush=True)

        result = run_experiment(n, time_limit=TIME_LIMIT)
        all_results.append(result)

        # ── Per-run console summary ───────────────────────────────────────────
        status = result["solved_status"]
        t      = result["execution_time"]
        mem_kb = result["peak_memory"] / 1024

        if result["timeout_status"]:
            print(f"TIMEOUT after {t:.1f}s  |  peak mem: {mem_kb:.2f} KB")
        else:
            print(f"{status} in {t:.6f}s  |  peak mem: {mem_kb:.2f} KB")

        # ── Chessboard (small N only) ─────────────────────────────────────────
        if result["final_state"] is not None and n <= BOARD_LIMIT:
            print(f"\n  Board for N={n}:")
            print_board(result["final_state"])
            print(f"  State array: {result['final_state']}")

    # ── Aggregate results table ───────────────────────────────────────────────
    print_results_table(all_results)

    # ── Written analysis ──────────────────────────────────────────────────────
    print("""
ANALYSIS
========
Exponential Complexity
  The DFS backtracking algorithm explores an implicit search tree whose
  branching factor is O(n) and whose depth is exactly n.  In the worst
  case (no pruning) the number of leaf nodes is n^n; with pruning it
  collapses to roughly n! / k for some constant k, which is still super-
  polynomial.  Even the pruned tree grows faster than any fixed-degree
  polynomial in n.

Why Small N is Fast
  For small boards (N <= 50) the first valid solution typically appears
  within the first few thousand nodes visited.  The left-most branch of
  the search tree often reaches a solution with few backtracks, so the
  algorithm finishes in milliseconds.

Why Large N Times Out
  As n grows, the density of valid placements in the search space drops
  sharply.  The solver must backtrack far more often, visiting an
  exponentially larger fraction of the tree before finding (or proving
  the absence of) a solution.  For N >= ~80-100 on modern hardware this
  crosses the 300-second budget.

Practical Remedies for Large N
  1. Constraint propagation — forward checking + arc-consistency (AC-3)
     eliminate invalid column choices before recursing, drastically
     reducing the number of nodes visited.
  2. Smart heuristics — Minimum Remaining Values (MRV) and degree
     heuristics guide the search toward promising branches first.
  3. Min-conflicts local search — starts with a random complete
     assignment and iteratively repairs conflicts; solves N=1,000,000
     in O(n) average time.
  4. Bit-manipulation DFS — encodes the column/diagonal sets as integers
     and uses bitwise AND/OR/shift to check safety in O(1), giving a
     ~64x constant-factor speedup over the array version shown here.
""")


if __name__ == "__main__":
    main()