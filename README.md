#### Elmira K.Aghdam

Koç University

\----------------------------------------------------------------------

# Basin of Attraction

**Where do local searchers end up on a smooth landscape versus a rugged one?**

This repository compares two classic models of a performance landscape: the
smooth **PN** (polynomial) landscape and the rugged **NK** landscape, using the
simplest possible search: agents that only climb locally. By dropping a large
crowd of agents at random and letting each one hill-climb, we can see the
*basin-of-attraction* structure of each landscape: how many peaks there are, how
big their catchment areas are, and how the crowd spreads out over them.

The headline result is short. On the smooth PN landscape the crowd keeps climbing
for a long time and finishes **high**; on the rugged NK landscape it freezes
almost immediately and finishes **lower**. Read through the basins, that says PN
funnels most agents toward a few strong peaks, while NK traps them on a swarm of
mediocre local optima.

\---

## What's in here

|File|What it is|
|-|-|
|`local\\\\\\\_search.py`|The Step-1 simulation: local search on PN and NK, producing the performance and fraction-moving figures.|
|`corner\\\\\\\_verification.py`|A direct check of the PN peaks by enumerating corner solutions (see `CORNER\\\\\\\_VERIFICATION.md`).|
|`CORNER\\\\\\\_VERIFICATION.md`|Why every PN local optimum is a corner of the cube, and how we count them analytically.|
|`figures/`|The plots discussed below.|
|`data/PN\\\\\\\_local\\\\\\\_optima\\\\\\\_summary.csv`|One row per landscape from the corner enumeration.|

You do not need to run anything to follow the results — every figure is already
in `figures/`.

\---

## Background

A **performance landscape** maps a configuration of choices (a strategy, a
product design, an organisation) to a performance score. With `N` binary or
near-continuous choices, the set of configurations is a high-dimensional space,
and performance is the "height" at each point.

**Local search** is the most myopic way to move on that landscape: change one
choice at a time, keep the change only if it improves performance, and otherwise
stay. An agent doing this can never jump across a valley — it can only walk
uphill from where it started. So wherever it ends up is decided entirely by its
starting point.

A **basin of attraction** is the set of starting points that all drain to the
same local peak. If one peak has a huge basin, most randomly placed agents will
climb to it, and the crowd ends up concentrated and high-performing. If there are
many peaks with small, comparable basins, the crowd scatters and most agents get
stuck on whatever mediocre peak happened to be nearby.

We compare two landscapes of the same size:

* **PN (polynomial)** — a smooth landscape built from interaction terms among the
choices. It is differentiable, neighbouring points are correlated, and (as
Rahmandad shows) it tends to have relatively few peaks. Choices here are treated
as near-continuous (each runs over `0, 1, …, 100`).
* **NK** — the standard rugged benchmark. Each choice's payoff depends on `K`
other choices, and tuning `K` tunes the ruggedness. Choices are binary.

Both are run at `N = 15`, with PN depth `m = 5` and NK interaction `K = 5`.

\---

## The experiment

Step 1 is **pure local search**. Each agent:

1. starts from a deliberately weak position (normalised performance below `0.4`),
2. repeatedly proposes a one-step change to a single choice,
3. accepts it only if it improves performance,
4. stops only if it reaches perfect performance (which essentially never
happens), so in practice it keeps trying until no local move helps.

We run **30 landscapes × 500 agents × 7000 iterations** and average across them.

\---

## Results

### 1\. Performance over time

!\[Performance comparison](figures/performance\_comparison.png)

Both curves are normalised so `0` is the worst corner and `1` is the global peak.

* **NK (right)** shoots up in the first \~50 steps and then flatlines around
`0.85`. The agents reach a local optimum almost instantly and then sit there —
no local move can improve them.
* **PN (left)** climbs slowly and steadily for thousands of steps, eventually
passing `0.9` and still inching upward at iteration 7000.

So the smooth landscape ends up clearly higher, but it takes a long time to get
there. The rugged landscape settles fast and settles low.

### 2\. When does the crowd stop moving?

!\[Fraction jumping](figures/fraction\_jumping.png)

This plots the fraction of agents that actually moved on each step. When it falls
below the dotted threshold (and stays there), the crowd has reached
**equilibrium** — almost nobody can improve any more. The red line marks the mean
equilibrium time `t\\\\\\\*`.

* **NK** reaches equilibrium at about **t\* = 55**. Because choices are binary,
an agent can only flip bits, so it hits a local optimum within a few dozen moves
and then stops cold.
* **PN** reaches equilibrium at about **t\* = 5648** — roughly a hundred times
later. Two things are going on. The choices are near-continuous, so climbing a
peak takes many small steps rather than a handful of flips; and, more
importantly, the agents are still finding improving moves for a long time as
they grind up toward strong, dominant peaks instead of getting stuck early.

The contrast in `t\\\\\\\*` is the cleanest single number in the whole comparison: PN
keeps making progress long after NK has frozen.

### 3\. How many peaks, and where does the crowd pile up?

!\[Coupon collector certification](figures/coupon\_collector.png)

The top panels count the **distinct basins** the crowd discovered per landscape;
the bottom panels show each agent's status (settled on a confirmed basin /
settled but under-sampled / still moving).

* **PN** has about **24 distinct local optima** per landscape, and a sizeable
share of agents are still moving at the cutoff (the red slices) — consistent
with the very late equilibrium above.
* **NK** has about **204 distinct local optima** per landscape, and almost every
agent is already settled (nearly all green). The landscape is far more rugged,
and every agent is trapped quickly in one of its many small basins.

That \~24-versus-\~204 gap is the ruggedness story in one figure: **NK is much more
rugged than PN**, which matches Rahmandad's finding that the number of peaks grows
far faster under NK than under the PN generalisation.

#### A word on the coupon-collector idea

How do we know the crowd has actually found *all* the peaks, rather than just the
easy ones? This is the classic **coupon collector** problem. If a landscape has
`F` basins and an agent lands in each with some probability, then collecting the
full set of basins is like collecting a full set of coupons: for `F` equally
likely coupons you need about `F · ln(F)` draws on average to see every one, and
the *rare* coupons (the small basins) are what make you wait.

We use that logic in reverse. A basin is treated as **confirmed** once enough
agents have landed in it to rule out a fluke — i.e. clearly more than the
coupon-collector statistics would attribute to chance. Basins that were found but
are still thinly populated are flagged as "quiet" rather than confirmed, and
agents who have not settled yet are counted separately. The confirmed counts in
the figure (PN ≈ 24, NK ≈ 204) are what we then cross-check against a completely
independent method in the next section.

### Reading the three figures together

The same picture explains all of them. PN is smooth and has **few peaks with very
unequal basins** — one large basin tends to dominate, so most agents funnel onto a
strong peak and the crowd ends up high (this lopsidedness in basin size is exactly
what Rahmandad reports for PN, and continuous choices amplify it). The long
equilibrium time is the price of that smooth climb. NK is rugged and has **many
peaks with small, comparable basins**, so agents are trapped quickly and scattered
across mediocre optima, giving fast equilibrium and lower performance.

In one line: **on PN the crowd distributes around a few strong peaks; on NK it
gets stuck on many local optima.**

\---

## Verifying the peaks directly

The basin counts above are *inferred* from where a search heuristic ends up. In
`CORNER\\\\\\\_VERIFICATION.md` we check the PN side directly: because every PN local
optimum is provably a corner of the choice cube, we can enumerate all `2^N`
corners and test each one. That independent count (mean ≈ 24.8 peaks per
landscape) lands right on top of the coupon-collector count (≈ 24), which is the
confirmation that the basin-of-attraction reading is sound.

\---

## Reproducing the figures

```bash
pip install -r requirements.txt
python local\\\\\\\_search.py          # -> figures/performance\\\\\\\_comparison.png, figures/fraction\\\\\\\_jumping.png
python corner\\\\\\\_verification.py   # -> figures/pn\\\\\\\_optima\\\\\\\_analytical.png, data/PN\\\\\\\_local\\\\\\\_optima\\\\\\\_summary.csv
```

The simulation uses `numba` to compile its inner loops, so the first run pauses
briefly to compile and then runs fast.

\---

## Reference

The PN landscape, the PN/NK comparison, the corner-solution result, and the basin
heterogeneity findings all come from:

> Rahmandad, H. (2019). Interdependence, Complementarity, and Ruggedness of
> Performance Landscapes. \\\\\\\*Strategy Science\\\\\\\*, 4(3), 234–249.

Appendix A of that paper's online supplement contains the proof that PN local
optima are corner solutions, which underpins `CORNER\\\\\\\_VERIFICATION.md`.

