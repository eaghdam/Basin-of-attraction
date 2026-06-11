#### Elmira K.Aghdam

Koç University

\----------------------------------------------------------------------

# Verifying the Basins: PN Local Optima Are Corner Solutions

The basin counts in the [main README](README.md) are read off a search heuristic
— we watch where a crowd of local searchers settles and infer the peaks. This
document does the same thing a second way, with no search at all, to confirm the
picture.

The key fact that makes a direct check possible is that on a PN landscape **every
local optimum sits at a corner** of the choice hypercube — that is, with every
choice pinned to its minimum or its maximum. So instead of searching, we can just
list all `2^N` corners and ask which ones are peaks.

\---

## Why every PN local optimum is a corner

This is proved in Appendix A of Rahmandad (2019). The intuition is short.

The PN performance function is smooth: you can differentiate it as many times as
you like. For a peak in the *interior* of the cube (not on any boundary), calculus
gives the usual two conditions: the gradient must be zero, and the matrix of
second derivatives (the Hessian) must be **negative definite** — informally, the
surface must curve downward in every direction.

Now look at the structure of PN. Every term in the polynomial is *multilinear*: it
is at most degree 1 in any single choice. Differentiate any choice twice and you
get zero. That means the Hessian has **zeros all along its diagonal**.

A basic fact about matrices is that the sum of the eigenvalues equals the sum of
the diagonal (the trace). Here the trace is zero, so the eigenvalues sum to zero.
But a negative-definite matrix needs *all* of its eigenvalues to be negative,
which would make their sum negative — a contradiction. So (barring degenerate
cases) the PN Hessian can never be negative definite, and **there can be no
interior peak**. At least one choice must be sitting at a boundary.

Then comes a one-line induction. Fix that boundary choice at its bound and you are
left with a performance function over the remaining choices — which is *itself*
just a smaller PN function. The same argument applies again, forcing another
choice to a boundary, and so on, until **every** choice is at a bound. That is a
corner.

So the search for PN peaks is really a search over the `2^N` corners, nothing more.

\---

## Finding the optima directly

For each PN landscape:

1. **Enumerate all `2^N` corners** and evaluate performance at each.
2. **Test each corner** with the first-order (KKT) optimality condition for a
corner point. At a corner, a choice can only be moved *inward*, so a corner is
a local optimum when, for every choice `i`:

   * if `s\_i` is at its minimum: the gradient in that direction is `≤ 0`
(stepping inward would not improve performance), and
   * if `s\_i` is at its maximum: the gradient is `≥ 0` (same conclusion).

   A tiny tolerance (`1e-6`) absorbs floating-point noise.

3. **Drop the single global peak** and summarise the remaining local optima.

   There is a neat shortcut that makes this exact and easy to trust. Because PN is
*linear* along any single choice, the gradient in direction `i` is precisely the
performance change you would get by flipping choice `i` from one bound to the
other. So the KKT corner test is the continuous-space twin of the familiar
single-bit-flip local-optimum test — and indeed the two give identical answers,
which is a good sanity check on the code.

   The implementation is in [`corner\_verification.py`](corner_verification.py).

   \---

   ## Result

   !\[PN local optima — analytical verification](figures/pn\_optima\_analytical.png)

   Across 100 PN landscapes (`N = 15`, `m = 5`, coefficients in `\[-10, 10]`):

* **Left — how many peaks.** PN landscapes carry a **mean of \~24.8 local optima**
(excluding the global peak), with a median of 22. A handful are nearly flat with
just a few peaks; a few are unusually rugged with 50+ — but the distribution
sits firmly in the low tens, not the hundreds.
* **Middle — how good the peaks are.** Pooling every local optimum, their
normalised quality centres around **0.75**. Most PN local optima are actually
pretty good — well above the worst corner — which is part of why agents that
climb them still finish high.
* **Right — per-landscape spread.** For each landscape, the best local optimum is
usually close to the global peak, while the worst trails well below, with a wide
range in between.

  \---

  ## The point of the cross-check

  The number that matters is **\~24.8**. The coupon-collector method in the main
README, which counts basins from where the search crowd actually settles, found
**\~24** confirmed basins per PN landscape. Two completely different methods — one
a search heuristic over near-continuous choices, the other an exhaustive
analytical enumeration of corners — land on the same count.

  That agreement is the verification: the basin-of-attraction picture we read off
the local-search runs is not an artefact of the search procedure. PN really does
have only a couple dozen peaks, far fewer than NK's couple hundred, and that is
why local searchers on PN concentrate around strong peaks while NK searchers stay
stuck on many mediocre ones.

  \---

  ## Reference

  > Rahmandad, H. (2019). Interdependence, Complementarity, and Ruggedness of
> Performance Landscapes. \*Strategy Science\*, 4(3), 234–249.
> (Appendix A of the online supplement: \*Why local maxima in PN landscape are
> corner solutions\*.)

