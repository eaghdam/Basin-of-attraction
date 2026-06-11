"""
Corner-solution verification of PN local optima
===============================================

The local-search crowd in local_search.py *infers* the basin structure of a PN
landscape from where agents come to rest. Here we check that picture directly.

Rahmandad (2019) proves that every local optimum of a PN landscape sits at a
*corner* of the choice hypercube - every choice pinned to its minimum or maximum
(the intuition is in CORNER_VERIFICATION.md). That means we do not have to trust
a search heuristic to map the peaks: we can enumerate all 2^N corners and keep
exactly the ones that pass the first-order (KKT) optimality test for a corner.

For a corner s and choice i, let g_i be the gradient of performance in direction
i. The corner is a local optimum when, for every choice i:
    s_i at its minimum (0)  ->  g_i <= 0   (stepping inward would not help)
    s_i at its maximum (1)  ->  g_i >= 0   (stepping inward would not help)
A small tolerance DERIV_TOL absorbs floating-point noise.

Because the PN function is linear along any single choice, g_i is exactly the
performance change you would get by flipping choice i. So this analytical test
is the continuous-space twin of the familiar single-bit-flip local-optimum test.

We then drop the single global peak and summarise the remaining local optima:
how many there are per landscape, and how good they are.

Outputs
-------
  data/PN_local_optima_summary.csv     one row per landscape
  figures/pn_optima_analytical.png     count + quality of local optima

A note on the committed results
-------------------------------
The CSV and figure shipped in this repository come from a run over 100
landscapes (the values quoted in the writeup). Re-running this script overwrites
them with your own run; the numbers will be close but not identical because the
random landscapes differ.
"""

import math
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit

# ---------------------------------------------------------------------------
# Settings (match local_search.py)
# ---------------------------------------------------------------------------
N            = 15
M            = 5
CMAX         = 10
N_LANDSCAPES = 100      # this analysis is cheap, so we use more landscapes
DERIV_TOL    = 1e-6     # tolerance for the gradient-sign test
SEED         = 123456

C_PN = "#5B4FA8"


# ---------------------------------------------------------------------------
# PN terms (same construction as local_search.py)
# ---------------------------------------------------------------------------
def build_pn_terms(n, m):
    rows, degrees = [], []
    for d in range(2, m + 1):
        for combo in itertools.combinations(range(n), d):
            rows.append(list(combo) + [-1] * (m - d))
            degrees.append(d)
    return np.array(rows, np.int32), np.array(degrees, np.int32)


def n_pn_coeffs(n, m):
    return 1 + n + sum(math.comb(n, d) for d in range(2, m + 1))


@njit(cache=True, fastmath=True)
def pn_performance(c, s, terms, degrees):
    perf = c[0]
    for i in range(s.shape[0]):
        perf += c[1 + i] * s[i]
    base = 1 + s.shape[0]
    for t in range(terms.shape[0]):
        contrib = c[base + t]
        for col in range(degrees[t]):
            contrib *= s[terms[t, col]]
        perf += contrib
    return perf


@njit(cache=True, fastmath=True)
def pn_gradient(c, s, terms, degrees, n):
    """Gradient of the PN polynomial at corner s (each entry 0 or 1).

    Because every term is at most degree 1 in any single choice, the derivative
    in direction i is: the linear coefficient c_i, plus, for every interaction
    term that includes i, that term's coefficient times the product of the
    *other* choices in the term.
    """
    g = np.zeros(n)
    for i in range(n):
        g[i] = c[1 + i]
    base = 1 + n
    for t in range(terms.shape[0]):
        c_t = c[base + t]
        deg = degrees[t]
        for a in range(deg):
            i = terms[t, a]
            prod = c_t
            for b in range(deg):
                if b != a:
                    prod *= s[terms[t, b]]
            g[i] += prod
    return g


@njit(cache=True, fastmath=True)
def is_corner_optimum(g, s, n, tol):
    """KKT test: would stepping any single choice inward improve performance?"""
    for i in range(n):
        if s[i] == 0 and g[i] > tol:        # at minimum but rising  -> not optimal
            return False
        if s[i] == 1 and g[i] < -tol:       # at maximum but falling -> not optimal
            return False
    return True


@njit(cache=True, fastmath=True)
def scan_landscape(c, terms, degrees, n, tol):
    """Enumerate all 2^N corners; return fitnesses of the local optima."""
    n_corners = 1 << n
    fits = np.empty(n_corners)
    is_opt = np.zeros(n_corners, np.int8)
    s = np.zeros(n, np.float64)
    for code in range(n_corners):
        tmp = code
        for b in range(n - 1, -1, -1):
            s[b] = tmp % 2
            tmp //= 2
        fits[code] = pn_performance(c, s, terms, degrees)
        g = pn_gradient(c, s, terms, degrees, n)
        is_opt[code] = is_corner_optimum(g, s, n, tol)
    optima = fits[is_opt == 1]
    return optima, fits.min(), fits.max()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    np.random.seed(SEED)
    terms, degrees = build_pn_terms(N, M)
    n_coeffs = n_pn_coeffs(N, M)

    print(f"Scanning {N_LANDSCAPES} PN landscapes (n={N}, m={M}), "
          f"all {2 ** N} corners each ...\n")

    rows = []
    pooled_quality = []   # normalised fitness of every local optimum (excl. global)
    for L in range(N_LANDSCAPES):
        c = np.random.uniform(-CMAX, CMAX, n_coeffs)
        optima, lo, hi = scan_landscape(c, terms, degrees, N, DERIV_TOL)

        # normalise: 0 = worst corner, 1 = global peak
        norm = np.sort((optima - lo) / (hi - lo))
        locals_only = norm[:-1]                 # drop the single global peak (= 1.0)

        rows.append({
            "landscape":          L,
            "n_local_optima":     len(optima),  # includes the global peak
            "raw_fit_min":        lo,
            "raw_fit_max":        hi,
            "best_optimum_norm":  norm.max(),
            "worst_optimum_norm": norm.min(),
            "mean_optimum_norm":  norm.mean(),
            "std_optimum_norm":   norm.std(),
        })
        pooled_quality.extend(locals_only.tolist())

        if (L + 1) % 20 == 0:
            print(f"  {L + 1}/{N_LANDSCAPES} done")

    df = pd.DataFrame(rows)
    df.to_csv("data/PN_local_optima_summary.csv", index=False)

    counts = df["n_local_optima"].values - 1    # exclude global peak
    pooled = np.array(pooled_quality)
    print(f"\nLocal optima per landscape (excl. global): "
          f"mean {counts.mean():.2f}, median {np.median(counts):.1f}")
    print(f"Local-optimum quality (normalised): mean {pooled.mean():.3f}")

    plot(df, counts, pooled)
    print("Saved figures/pn_optima_analytical.png and "
          "data/PN_local_optima_summary.csv")


def plot(df, counts, pooled):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # panel 1 - how many local optima per landscape
    ax = axes[0]
    ax.hist(counts, bins=range(0, int(counts.max()) + 2),
            color=C_PN, alpha=0.85, edgecolor="white")
    ax.axvline(counts.mean(), color="black", ls="--",
               label=f"mean = {counts.mean():.2f}")
    ax.axvline(np.median(counts), color="gray", ls=":",
               label=f"median = {np.median(counts):.1f}")
    ax.set_title("Number of local optima per PN landscape\n"
                 "(analytical, corner KKT test - global peak excluded)",
                 fontweight="bold")
    ax.set_xlabel("Number of distinct local optima (excl. global peak)")
    ax.set_ylabel("Count (landscapes)")
    ax.legend()

    # panel 2 - pooled quality of local optima
    ax = axes[1]
    ax.hist(pooled, bins=30, color=C_PN, alpha=0.85, edgecolor="white")
    ax.axvline(pooled.mean(), color="black", ls="--",
               label=f"mean = {pooled.mean():.3f}")
    ax.set_title("Quality of local optima (excl. global peak)\n"
                 "(normalised fitness, pooled across landscapes)",
                 fontweight="bold")
    ax.set_xlabel("Normalised fitness  (0 = worst corner, 1 = global peak)")
    ax.set_ylabel("Count (optima)")
    ax.legend()

    # panel 3 - per-landscape best / mean / worst
    ax = axes[2]
    idx = np.arange(len(df))
    ax.fill_between(idx, df["worst_optimum_norm"], df["best_optimum_norm"],
                    color=C_PN, alpha=0.20, label="local optima range (worst->best)")
    ax.plot(idx, df["best_optimum_norm"], "o-", color=C_PN, ms=4,
            label="best local optimum")
    ax.plot(idx, df["mean_optimum_norm"], "s--", color="black", ms=4,
            label="mean local optimum")
    ax.plot(idx, df["worst_optimum_norm"], "^:", color="firebrick", ms=4,
            label="worst local optimum")
    ax.set_title("Per-landscape local optima quality (excl. global peak)",
                 fontweight="bold")
    ax.set_xlabel("Landscape index")
    ax.set_ylabel("Normalised fitness")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")

    fig.suptitle(f"PN local optima - analytical verification  "
                 f"(n={N}, m={M}, cmax={CMAX}, deriv_tol={DERIV_TOL:g})",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/pn_optima_analytical.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
