"""
Basin of Attraction - Step 1: pure local search on PN and NK landscapes
=======================================================================

Idea
----
Drop a crowd of agents at random onto a performance landscape and let each one
hill-climb with *local* moves only. An agent changes one choice at a time and
keeps the change only if performance improves; otherwise it stays put. There are
no global jumps and no restarts. Given enough time, every agent comes to rest on
the local peak whose "basin of attraction" contained its starting point.

By watching where the crowd settles we can read off the basin structure of the
landscape. A few large basins funnel most agents onto a handful of strong peaks;
many small basins scatter agents across many mediocre peaks.

We run this on two landscapes and compare:
  - PN : a smooth polynomial landscape (continuous-style choices, 0..RESOLUTION)
  - NK : the classic rugged NK landscape (binary choices)

What the script produces
------------------------
  figures/performance_comparison.png   mean performance over time, PN vs NK
  figures/fraction_jumping.png         share of agents still moving over time

A note on speed
---------------
The inner loops are wrapped with numba's @njit so they compile to fast machine
code. Those decorators are the only unusual thing here - the logic inside each
function is ordinary Python. You do not need to run this to read the results;
the figures are already in the figures/ folder.
"""

import math
import itertools
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

# ---------------------------------------------------------------------------
# Settings  (these reproduce the figures in this folder)
# ---------------------------------------------------------------------------
N            = 15      # number of choices = landscape dimensions
M            = 5       # PN: deepest interaction (max polynomial degree)
K            = 5       # NK: how many other choices each choice depends on
RESOLUTION   = 100     # PN: each choice takes values 0, 1, ..., RESOLUTION
CMAX         = 10      # PN: coefficients drawn from Uniform(-CMAX, CMAX)

ITERATIONS   = 7000    # local-search steps per agent
N_AGENTS     = 500     # agents per landscape
N_LANDSCAPES = 30      # independent landscapes to average over

START_CEILING = 0.4    # agents start from a weak position (normalised perf < 0.4)
GOAL          = 1.0    # an agent stops only at perfect performance (= 1.0),
                       # so in practice it searches until nothing improves

# "equilibrium" = the crowd has (almost) stopped moving
EQUIL_THRESHOLD = 0.02  # "stopped" means fewer than 2% of agents move ...
EQUIL_WINDOW    = 10     # ... averaged over this many consecutive steps

SEED = 123456

# colours
C_PN = "#5B4FA8"
C_NK = "#D95F02"


# ===========================================================================
# PN landscape - a smooth polynomial
# ===========================================================================
# Performance of a choice vector s is:
#     pi(s) = c0 + sum_i c_i s_i + (interaction terms up to degree M)
# Every term is "multilinear": at most degree 1 in any single choice. That one
# property is what forces all PN local optima to sit at the corners of the cube
# (see CORNER_VERIFICATION.md).

def build_pn_terms(n, m):
    """Return the interaction terms: which choices each term multiplies together.

    Each row lists the choice indices in one term, padded with -1 so all rows
    have the same width. degrees[t] is how many choices term t multiplies.
    """
    rows, degrees = [], []
    for d in range(2, m + 1):
        for combo in itertools.combinations(range(n), d):
            rows.append(list(combo) + [-1] * (m - d))
            degrees.append(d)
    if not rows:
        return np.empty((0, max(m, 1)), np.int32), np.empty(0, np.int32)
    return np.array(rows, np.int32), np.array(degrees, np.int32)


def n_pn_coeffs(n, m):
    """Total coefficients: 1 constant + n linear + all interaction terms."""
    return 1 + n + sum(math.comb(n, d) for d in range(2, m + 1))


def make_pn_landscape(n_coeffs):
    """A PN landscape is just its coefficient vector, drawn at random."""
    return np.random.uniform(-CMAX, CMAX, n_coeffs)


@njit(cache=True, fastmath=True)
def _round_res(x, resol):
    y = x * resol
    y = math.floor(y + 0.5) if y >= 0 else math.ceil(y - 0.5)
    return y / resol


@njit(cache=True, fastmath=True)
def pn_performance(c, s, terms, degrees, resol):
    """Evaluate the PN polynomial at choice vector s (each entry in [0, 1])."""
    perf = c[0]
    for i in range(s.shape[0]):
        perf += c[1 + i] * s[i]
    base = 1 + s.shape[0]
    for t in range(terms.shape[0]):
        contrib = c[base + t]
        for col in range(degrees[t]):
            contrib *= s[terms[t, col]]
        perf += contrib
    return _round_res(perf, resol)


@njit(cache=True, fastmath=True)
def pn_min_max(c, all_corners, terms, degrees, resol):
    """Min and max performance over all 2^N corners (used to normalise to [0, 1]).

    The extremes of a multilinear function over a box always sit at corners, so
    these corner values are also the true min and max over the continuous cube.
    """
    lo, hi = 1e30, -1e30
    for i in range(all_corners.shape[0]):
        p = pn_performance(c, all_corners[i].astype(np.float64),
                           terms, degrees, resol)
        if p < lo:
            lo = p
        if p > hi:
            hi = p
    return lo, hi


# ===========================================================================
# NK landscape - the classic rugged benchmark
# ===========================================================================
# Each of the N choices contributes a random payoff that depends on its own
# value and the values of K other choices. Performance is the average of the N
# contributions. Larger K means more interaction and a more rugged landscape.

def make_nk_landscape(n, k):
    """Return (contribution table, neighbour list) for one NK landscape."""
    table = np.random.uniform(0.0, 1.0, size=(n, 2 ** (k + 1)))
    neighbours = np.array(
        [[(i + j + 1) % n for j in range(k)] for i in range(n)], np.int32)
    return table, neighbours


@njit(cache=True, fastmath=True)
def nk_performance(table, neighbours, s, n, k):
    total = 0.0
    for i in range(n):
        idx = s[i]
        for j in range(k):
            idx = idx * 2 + s[neighbours[i, j]]
        total += table[i, idx]
    return total / n


@njit(cache=True, fastmath=True)
def nk_min_max(table, neighbours, n, k):
    """Min and max performance over all 2^N points (used to normalise to [0, 1])."""
    lo, hi = 1e30, -1e30
    s = np.zeros(n, np.int32)
    for cfg in range(1 << n):
        tmp = cfg
        for b in range(n - 1, -1, -1):
            s[b] = tmp % 2
            tmp //= 2
        p = nk_performance(table, neighbours, s, n, k)
        if p < lo:
            lo = p
        if p > hi:
            hi = p
    return lo, hi


# ===========================================================================
# Local search (Step 1): change one choice, keep it only if it helps
# ===========================================================================

@njit(cache=True, fastmath=True)
def _aggregate(perf, moved, n_agents, iters):
    """Average across agents at every iteration."""
    perf_curve = np.zeros(iters)
    moving_curve = np.zeros(iters)
    for j in range(iters):
        ps = 0.0
        ms = 0.0
        for a in range(n_agents):
            ps += perf[a, j]
            ms += moved[a, j]
        perf_curve[j] = ps / n_agents
        moving_curve[j] = ms / n_agents
    return perf_curve, moving_curve


@njit(cache=True, fastmath=True, parallel=True)
def run_pn(c, terms, degrees, lo, hi, n, resol, iters, n_agents,
           start_ceiling, goal):
    """Run a crowd of local-searching agents on one PN landscape.

    Returns, for each iteration:
      perf_curve[j]   = average normalised performance across agents
      moving_curve[j] = fraction of agents that moved on step j
    """
    perf = np.zeros((n_agents, iters))
    moved = np.zeros((n_agents, iters), np.int8)

    for a in prange(n_agents):
        # start somewhere weak
        while True:
            s = np.random.randint(0, resol + 1, n)
            p = (pn_performance(c, s / resol, terms, degrees, resol) - lo) / (hi - lo)
            if p < start_ceiling:
                break
        perf[a, 0] = p

        for j in range(1, iters):
            if p >= goal:                       # good enough - stop moving
                moved[a, j] = 0
            else:
                # nudge one choice up or down by a single step
                dim = np.random.randint(0, n)
                trial = s.copy()
                if 1 <= trial[dim] <= resol - 1:
                    step = 1 if np.random.rand() > 0.5 else -1
                elif trial[dim] < 1:
                    step = 1
                else:
                    step = -1
                trial[dim] = max(0, min(resol, trial[dim] + step))
                p_trial = (pn_performance(c, trial / resol, terms, degrees, resol)
                           - lo) / (hi - lo)
                if p_trial > p:                 # keep the move only if it improves
                    s = trial
                    p = p_trial
                    moved[a, j] = 1
                else:
                    moved[a, j] = 0
            perf[a, j] = p

    return _aggregate(perf, moved, n_agents, iters)


@njit(cache=True, fastmath=True, parallel=True)
def run_nk(table, neighbours, lo, hi, n, k, iters, n_agents,
           start_ceiling, goal):
    """Same local search, on one NK landscape (binary choices: flip a bit)."""
    perf = np.zeros((n_agents, iters))
    moved = np.zeros((n_agents, iters), np.int8)

    for a in prange(n_agents):
        while True:
            s = np.zeros(n, np.int32)
            for b in range(n):
                s[b] = np.random.randint(0, 2)
            p = (nk_performance(table, neighbours, s, n, k) - lo) / (hi - lo)
            if p < start_ceiling:
                break
        perf[a, 0] = p

        for j in range(1, iters):
            if p >= goal:
                moved[a, j] = 0
            else:
                bit = np.random.randint(0, n)
                trial = s.copy()
                trial[bit] = 1 - trial[bit]
                p_trial = (nk_performance(table, neighbours, trial, n, k)
                           - lo) / (hi - lo)
                if p_trial > p:
                    s = trial
                    p = p_trial
                    moved[a, j] = 1
                else:
                    moved[a, j] = 0
            perf[a, j] = p

    return _aggregate(perf, moved, n_agents, iters)


def equilibrium_time(moving_curve, threshold=EQUIL_THRESHOLD, window=EQUIL_WINDOW):
    """First iteration at which the moving fraction stays below `threshold` for
    `window` consecutive steps. Returns len(curve) if the crowd never settles."""
    for t in range(window - 1, len(moving_curve)):
        if np.mean(moving_curve[t - window + 1: t + 1]) < threshold:
            return t
    return len(moving_curve)


# ===========================================================================
# Run all landscapes and average
# ===========================================================================

def main():
    np.random.seed(SEED)

    terms, degrees = build_pn_terms(N, M)
    n_coeffs = n_pn_coeffs(N, M)
    all_corners = np.array(list(itertools.product([0, 1], repeat=N)), np.int8)

    print(f"PN n={N} m={M}  |  NK K={K}")
    print(f"{N_LANDSCAPES} landscapes x {N_AGENTS} agents x {ITERATIONS} iterations\n")

    pn_perf = np.zeros((N_LANDSCAPES, ITERATIONS))
    pn_move = np.zeros((N_LANDSCAPES, ITERATIONS))
    nk_perf = np.zeros((N_LANDSCAPES, ITERATIONS))
    nk_move = np.zeros((N_LANDSCAPES, ITERATIONS))
    pn_tstar = np.zeros(N_LANDSCAPES, int)
    nk_tstar = np.zeros(N_LANDSCAPES, int)

    for L in range(N_LANDSCAPES):
        # --- PN ---
        c = make_pn_landscape(n_coeffs)
        lo, hi = pn_min_max(c, all_corners, terms, degrees, RESOLUTION)
        pc, mc = run_pn(c, terms, degrees, lo, hi, N, RESOLUTION,
                        ITERATIONS, N_AGENTS, START_CEILING, GOAL)
        pn_perf[L], pn_move[L] = pc, mc
        pn_tstar[L] = equilibrium_time(mc)

        # --- NK ---
        table, nbr = make_nk_landscape(N, K)
        lo, hi = nk_min_max(table, nbr, N, K)
        pc, mc = run_nk(table, nbr, lo, hi, N, K,
                        ITERATIONS, N_AGENTS, START_CEILING, GOAL)
        nk_perf[L], nk_move[L] = pc, mc
        nk_tstar[L] = equilibrium_time(mc)

        print(f"  landscape {L + 1:>2}/{N_LANDSCAPES}  "
              f"PN t*={pn_tstar[L]:>5}   NK t*={nk_tstar[L]:>4}")

    print(f"\nFinal performance   PN {pn_perf[:, -1].mean():.3f}   "
          f"NK {nk_perf[:, -1].mean():.3f}")
    print(f"Mean equilibrium    PN {pn_tstar.mean():.0f}   "
          f"NK {nk_tstar.mean():.0f}")

    plot_performance(pn_perf, nk_perf)
    plot_fraction_moving(pn_move, nk_move, pn_tstar, nk_tstar)
    print("\nSaved figures/performance_comparison.png and figures/fraction_jumping.png")


def plot_performance(pn_perf, nk_perf):
    x = np.arange(ITERATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, data, col, name in zip(
            axes, [pn_perf, nk_perf], [C_PN, C_NK],
            [f"PN  (n={N}, m={M})", f"NK  (K={K})"]):
        mean, sd = data.mean(0), data.std(0)
        ax.fill_between(x, mean - sd, mean + sd, color=col, alpha=0.18, label="+/-1 SD")
        ax.plot(x, mean, color=col, lw=1.8, label="Mean performance")
        ax.axhline(GOAL, color="black", ls="--", lw=1.0, label=f"goal = {GOAL}")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Normalised performance")
        ax.set_ylim(-0.02, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.4)
    fig.suptitle("Step 1 - local search only", fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/performance_comparison.png", dpi=180, bbox_inches="tight")


def plot_fraction_moving(pn_move, nk_move, pn_tstar, nk_tstar):
    x = np.arange(ITERATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, data, tstar, col, name in zip(
            axes, [pn_move, nk_move], [pn_tstar, nk_tstar], [C_PN, C_NK],
            [f"PN  (n={N}, m={M})", f"NK  (K={K})"]):
        mean = data.mean(0)
        for row in data:                        # thin lines: individual landscapes
            ax.plot(x, row, color=col, lw=0.3, alpha=0.12)
        ax.plot(x, mean, color=col, lw=2.0, label="Mean fraction moving")
        ax.axhline(EQUIL_THRESHOLD, color="black", ls=":", lw=1.1,
                   label=f"Threshold {EQUIL_THRESHOLD}")
        settled = tstar[tstar < ITERATIONS]
        if settled.size:
            ax.axvline(settled.mean(), color="red", ls="--", lw=1.2,
                       label=f"Mean t*={settled.mean():.0f}")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Fraction moving")
        ax.set_ylim(-0.02, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.4)
    fig.suptitle("Step 1 - local search only - fraction of agents still moving",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/fraction_jumping.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
