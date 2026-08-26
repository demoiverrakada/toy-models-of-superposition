# THEORY — Toy Models of Superposition, and recovering features with SAEs

A complete, from-first-principles explanation of the theory behind this project:
what we are doing, what we are *supposed* to do, how we do it, and — just as
important — where the toy setting flatters the results. Read it top to bottom;
each part motivates the next.

This is the pedagogical companion to the [`README`](README.md) (which is the
quick reference) and the code in [`src/`](src/).

One thing up front: **this is a reproduction, not new research.** Everything below
explains *known* results and re-derives them from scratch so they're easy to
understand. None of it is a novel contribution. The value is in seeing clearly how
the pieces fit — and in being honest about where the toy setting makes the results
look stronger than they'd be on a real model (Part 6 collects those caveats).

---

## Part 0 — The big picture: why this project exists

Neural networks represent concepts as **directions in activation space**. A
"feature" — say *"this text is about dogs"* or *"we are inside a quote"* —
corresponds to some direction **v** in the activation vector at a layer; the
feature is "on" to the extent the activation points along **v**.

The dream of mechanistic interpretability is: *decompose a model's activations
into a list of human-understandable features, and you can read the model's
mind.* The obstacle is **superposition**:

> A model can represent **more features than it has dimensions** by storing them
> as *overlapping* directions, and it does this whenever the features are
> **sparse** (rarely active at the same time).

Superposition is why you cannot read features off individual neurons — a single
neuron participates in many unrelated features (it is **polysemantic**). The
proposed fix is a **sparse autoencoder (SAE)**: a tool that takes tangled
activations and un-mixes them back into a larger set of clean, one-meaning-each
features.

This project teaches that whole arc in three phases:

1. **Phase 1 — Create and measure superposition** in a tiny toy model where you
   can *see* it (reproducing Elhage et al. 2022, *Toy Models of Superposition*).
2. **Phase 2 — Recover the features with an SAE, and grade it against ground
   truth** — which you can only do in a toy model, because you *know* the true
   features.
3. **Phase 3 — Do it for real** on a small transformer, using the metrics you
   are forced to use when you *don't* have ground truth.

Phase 2 exists because of the punchline of the whole project: **on a real model
you cannot check whether your SAE is right.** So you first build a sandbox where
you *can* check, learn which quality signals are trustworthy, and only then go
to the real model.

---

## Part 1 — The theory of superposition

### 1.1 The setup: features, dimensions, and a bottleneck

Data is described by **n** independent features. In this project
([`data.py`](src/data.py)) a feature vector **x** ∈ ℝⁿ is generated like this:

- Each feature `i` is **active** with probability `feature_prob`, else exactly 0.
- When active, its value is drawn from Uniform[0, 1].

So a typical **x** is mostly zeros with a few positive entries. The one knob
that controls everything is:

    sparsity = 1 − feature_prob

- `feature_prob ≈ 1` → **dense**: almost every feature is on in every example.
- `feature_prob ≈ 0.01` → **very sparse**: usually one feature is on at a time.

There is deliberately *no* correlation structure between features — the point is
to isolate the effect of sparsity and nothing else.

### 1.2 The model: a bottleneck forces a choice

The toy model ([`model.py`](src/model.py)) squeezes **n** features through
**m < n** dimensions and tries to reconstruct them:

    h = W x                 (down-project to m dims)
    x̂ = ReLU(Wᵀh + b)       (up-project back to n)

with a single **tied** weight matrix `W` of shape `[m, n]` (same W encodes and
decodes). The geometry lives entirely in W:

- **Column `i` of W** is the direction feature `i` is stored along, in the
  m-dimensional bottleneck.
- Because `m < n`, **you cannot give every feature its own orthogonal
  direction.** The model must choose how to spend m dimensions over n features.

Two strategies:

- **Drop features (PCA-like):** keep the `m` most important features on
  orthogonal axes, set the other columns to ~0. Clean, no interference, but you
  lose n−m features.
- **Superposition:** give *all* n features directions, but let them overlap.
  Everything is represented, but any two features now interfere.

### 1.3 The key insight: sparsity makes superposition worth it

Overlap causes a cost — **interference** — and sparsity makes that cost rarely
get paid. If features `i` and `j` share overlapping directions, the model
confuses them whenever *both* are active. But if features are **sparse**, two
are rarely on together, so the collision almost never happens. Features "take
turns" using the same directions.

The trade-off:

- **Dense** → collisions constant → interference dominates → **don't overlap** →
  drop features → PCA.
- **Sparse** → collisions rare → interference cheap → **do overlap** →
  represent everything → superposition.

This is the single most important idea in the project. Phase 1 demonstrates and
measures it.

### 1.4 Importance: which features survive

When the model can't fit everything, which does it keep? The training loss
([`train.py`](src/train.py)) is **importance-weighted** reconstruction error:

    L = E_x  Σ_i  importance[i] · (x_i − x̂_i)²,     importance[i] = decay^i

with `decay` ∈ (0,1), so feature 0 matters most and later features matter
geometrically less. This ranks the features: under a tight bottleneck the model
spends capacity on high-importance features first. Without it, all features
would be interchangeable and "which survives" would have no answer.

### 1.5 The measuring tools

Everything you want to know is a property of W. Two lenses:

**(a) The Gram matrix** `G = WᵀW` (`model.gram()`), an n×n matrix:

- **Diagonal** `G[i,i] = ‖W_i‖²` = how strongly feature `i` is represented
  (0 = dropped).
- **Off-diagonal** `G[i,j] = W_i · W_j` = **interference** between features
  (0 = orthogonal = no superposition; nonzero = they overlap).

Running `train.py` on the default 5-in-2 config gives all five diagonals ≈ 1.28
(all features represented) with off-diagonals of ±1.0 and ±0.4 — that pattern
*is* a pentagon, numerically.

**(b) Feature dimensionality** `D_i` ([`metrics.py`](src/metrics.py)) — "how much
of a dimension does feature `i` get to itself":

              ‖W_i‖²
    D_i = ─────────────────,      Ŵ_i = W_i / ‖W_i‖
          Σ_j (Ŵ_i · W_j)²

- `D_i = 1` → feature `i` orthogonal to all others → owns a full dedicated
  dimension (no superposition).
- `D_i < 1` → it shares its direction → superposition.
- `D_i ≈ 0` → swamped / dropped.

Two facts make this the *right* lens, and they are the deep result of Phase 1:

1. **Total dimensionality is conserved:** Σ_i D_i ≈ m (= `n_hidden`), at *every*
   sparsity. The model always spends its full dimensional budget; superposition
   is precisely "spread a fixed budget of m dimensions over more than m
   features." (Measured: ΣD = 2.00 at every sparsity level — dead flat.)

2. **Symmetric geometries land on "sticky" fractions.** When k features
   symmetrically share a subspace of dimension d, each gets D = d/k:
   - `1` = dedicated dimension (1 feature, 1 dim)
   - `1/2` = antipodal pair (2 features on a line)
   - `2/3` = triangle (3 features at 120° in a plane)
   - `2/5` = pentagon (5 features sharing 2 dims)

   (Measured: at high sparsity all five features sit at exactly D = 0.40 = 2/5,
   a pentagon; at the dense end two sit at D ≈ 1.0 and the rest at ≈ 0 — PCA.)

### 1.6 The phase change

As sparsity rises, features don't fade in gradually. Each feature **switches on
at its own critical sparsity** — a sharp transition from "dropped"
(‖W_i‖² ≈ 0) to "represented" (‖W_i‖² jumps up). Because of the importance
ordering, important features switch on first. This threshold-like reorganization
is why it's a *phase change*, not a smooth dial.

**The four Phase-1 experiments** ([`experiments.py`](src/experiments.py)), each a
different view of the same story:

- `sweep`   — geometry (arrows) + Gram matrix from dense→sparse: watch it go
              pentagon.
- `phase`   — the phase change: # features represented vs sparsity.
- `dim`     — dimensions-per-feature: the sticky fractions and ΣD = m.
- `nhidden` — grow the bottleneck m; more capacity → more features; ΣD tracks m.

---

## Part 2 — The theory of sparse autoencoders (SAEs)

### 2.1 The problem SAEs solve

Phase 1 leaves a mess: the activations `h` are a tangle of overlapping features,
and individual coordinates of `h` are **polysemantic**. You cannot interpret the
model by reading its neurons.

But there is structure to exploit. Because features are sparse,

    h = W x = Σ_{i active} x_i · W_i

is a **sparse, non-negative combination of a few feature-directions** (columns of
W). "Un-mixing" `h` means: find a dictionary of directions and express `h` as a
sparse positive combination of them. If the dictionary lines up with the true
`W_i`, we've recovered the features. This is **dictionary learning / sparse
coding**, and the SAE is the tool.

### 2.2 The SAE architecture

The SAE ([`sae.py`](src/sae.py)) is itself a small autoencoder, but its hidden
layer is **wider** than its input (over-complete) and pushed to be **sparse**:

    f = ReLU((h − b_dec) W_encᵀ + b_enc)      encode → dict_size features
    ĥ = f W_dec + b_dec                        decode → reconstruct h

- `h` is the toy model's activation (dim m). `f` is the **feature activation
  vector** of dim `dict_size` ≫ m.
- Encoder: project `h` onto each dictionary direction, add a bias, ReLU.
  `f_k` = "how active is dictionary feature k."
- Decoder: rebuild `h` as `Σ_k f_k · W_dec[k]`. **The rows of `W_dec` are the
  learned dictionary directions.**
- ReLU makes features non-negative (present with strength f_k ≥ 0, never
  negatively present). The `− b_dec` / `+ b_dec` is a learned data center
  (Anthropic's standard formulation).

**Over-complete** (`dict_size` > n) is deliberate: the model had to *cram* n
features into m dims; to *un-cram* them the SAE needs at least n slots, and
giving it slack lets it discover the right number (spare slots go "dead").

### 2.3 The loss: reconstruction + sparsity

    L = ‖h − ĥ‖²   +   λ ‖f‖₁
        └ reconstruct ┘   └ sparsity ┘

- The **reconstruction** term forces `f` to actually encode `h`.
- The **L1 penalty** `λ‖f‖₁ = λ Σ_k |f_k|` is the crucial part. We want L0 (the
  count of nonzeros) small, but L0 is non-differentiable, so we use **L1 as a
  differentiable stand-in**: pushing the sum of magnitudes down drives most `f_k`
  to exactly 0. `λ` = `l1_coeff` is *the* dial trading "reconstruct well" vs
  "use few features." (See the norms appendix for why L1 and not L2.)

Why does sparsity recover the *right* features? The sparsest way to explain a
sum of a few true feature-directions is to use *those very directions*. Any
other basis needs more active components for the same points. Sparsity is the
inductive bias that points the dictionary at the ground truth.

### 2.4 One critical detail: decoder normalization

After every gradient step the code calls `normalize_decoder()`, forcing each
`W_dec[k]` to unit length. **Without this the L1 penalty is trivially
cheatable:** halve all `f_k` (shrinking the penalty) and double the decoder norms
(keeping reconstruction identical) → the "sparsity" term goes to zero without any
real sparsity. Unit-norm decoder directions remove the loophole so `f_k` carries
the real magnitude and the penalty bites. Standard, easy-to-miss, and the code
gets it right.

### 2.5 Grading: the thing you can't do on a real model

Because the toy's true features are literally the columns of W, we can **grade**
the SAE by direction-matching (`grade()` in
[`sae_experiment.py`](src/sae_experiment.py)):

For each true feature direction `W_i` (normalized), find the **best-matching**
dictionary direction by cosine similarity. The headline metric:

    MMCS = mean_i ( max_k cos(W_i, W_dec[k]) )

"Mean max cosine similarity" = "on average, how well is each true feature matched
by *some* dictionary direction." MMCS = 1.0 → perfect recovery.

Two honesty rules in the grading:

- **Only match against *alive* dictionary elements** — a dead direction that
  happens to point at a feature is not a recovery.
- **Only grade features the toy model actually *represents*** (‖W_i‖ > thresh) —
  a dropped feature has no direction to recover.

### 2.6 What Phase 2 shows — and its honest limits

- **"clean"** (16 features in 8 dims, very sparse): recovers **all 16, MMCS =
  1.000**, and lets spare slots die — it even discovers the true feature count.
- **"pentagon"** (5 in 2): only **partial, MMCS ≈ 0.91**. Not the SAE being
  dumb — **genuinely non-identifiable**. In 2D the directions are 72° apart, so
  "A and B both weakly on" gives the same activation as "the feature between
  them, strongly on." No method can tell them apart from activations alone.

**The honest limit:** Phase 2 is close to a *best case by construction*. The
toy's `h = Wx` is a **non-negative sparse linear combination of dictionary
directions** — *exactly* the generative model the L1 SAE assumes. So Phase 2
mostly shows an SAE can invert a problem it is perfectly specified for. Worth
doing as a sanity check, but it does **not** prove SAEs work on real
transformers, where features come from nonlinear computation and may not be
non-negative linear directions. Keep that caveat attached to MMCS = 1.000.

---

## Part 3 — Evaluating an SAE (the metrics, and why R² lies)

Leaving the toy world, you can't compute MMCS (no ground truth). You fall back on
proxies ([`eval_sae.py`](src/eval_sae.py)). Knowing which proxies are
trustworthy is the most useful thing this project teaches.

| Metric | Measures | Needs ground truth? |
|---|---|---|
| **R² / FVU** | Reconstruction quality (FVU = frac variance unexplained, R² = 1−FVU) | No |
| **L0** | Sparsity: avg # active features per input (want small) | No |
| **Dead fraction** | Dictionary slots that never fire | No |
| **MMCS** | Direction recovery | **Yes** |
| **Coverage** | Frac of true features matched at cos ≥ 0.9 | **Yes** |
| **Precision** | Frac of *alive dict directions* that are *real* features | **Yes** |
| **Faithfulness** | Correlation of recovered `f_k` with true feature magnitude | **Yes** |

### 3.1 The headline lesson: reconstruction R² is a near-useless quality signal

Run the same SAE on three regimes:

| Metric | clean | dense | pentagon |
|---|---|---|---|
| **R²** | 0.9997 | 0.9985 | 0.9997 |
| MMCS | 1.000 | 0.907 | 0.928 |
| Precision | 100% | **35%** | 75% |
| Faithfulness | 0.998 | 0.867 | 0.738 |

**R² ≈ 1.000 in *every* regime** — even the dense case where only ~35% of live
features are real. The SAE rebuilds activations beautifully while having found
*the wrong features*. Reconstruction quality tells you almost nothing about
whether the features are right. It's the metric everyone reaches for (needs no
ground truth) and it's the one that lies. The failure is only visible because the
toy has ground truth. This is why the field moved past the reconstruction/L0
frontier toward feature-level evaluation.

### 3.2 A nuance worth keeping (from a seed-variance check)

Rerunning the dense regime over 6 seeds:

- **R² = 0.9986 ± 0.0002** — rock-steady, and *blind*: unmoved while precision
  swings 0.23 → 0.44. That's "R² lies," airtight.
- But **R² ≈ 1 is partly baked in by low dimensionality.** Activations live in
  6–8 dims; any decent autoencoder reconstructs a 6-D vector nearly perfectly. In
  a real d_model = 768 model R² does *not* trivially saturate. The lesson's
  direction is right; the toy over-dramatizes it.
- Also: **every single-seed metric carries a ±0.06–0.08 seed error bar.** Numbers
  like "precision 0.24" or "MMCS 0.915" should be read as "≈0.9," not exact.

### 3.3 The L0-vs-reconstruction frontier

Sweep `λ` and plot **L0 (sparsity) vs FVU (reconstruction error)**. Higher `λ` →
sparser → worse reconstruction. A good SAE sits at the "knee" (sparse *and*
faithful). Coloring each point by MMCS shows, again, that a great spot on the
L0/FVU frontier does not guarantee good feature recovery.

---

## Part 4 — The theory of Phase 3 (SAE on a real transformer)

Now for real, with no ground truth ([`transformer_acts.py`](src/transformer_acts.py),
[`phase3_sae.py`](src/phase3_sae.py)).

### 4.1 The residual stream

A transformer has a central vector running through the whole network — the
**residual stream** — of width `d_model`. Every attention/MLP block reads from it
and *adds* back to it. It's the model's "main memory bus," where features live as
directions. We tap it at one layer (layer 4 of TinyStories-1M, d_model ≈ 64) and
collect one `d_model`-vector per token over a slice of text. Those are the `h` we
train the SAE on. Small model = cheap (CPU-friendly) and genuinely interpretable
(it writes coherent simple English).

### 4.2 The metric that replaces MMCS: CE-loss recovered

"Is the SAE faithful?" is answered *functionally*: substitute the SAE's
reconstruction back into the running model and see if it still works
(`ce_with_substitution`). Compare three next-token cross-entropy losses:

- `CE_clean`  — normal model (best case).
- `CE_SAE`    — with SAE reconstruction spliced in at the layer.
- `CE_ablate` — with the activation replaced by the dataset **mean** (worst case).

    CE recovered = 1 − (CE_SAE − CE_clean) / (CE_ablate − CE_clean)

"Of the damage that destroying this activation would do, how much does the SAE
avoid?" Measured: **92.3%** (CE 2.38 → 2.84 with SAE, vs 8.42 ablated), L0 ≈ 12.5,
R² ≈ 0.93.

**Caveats that inflate this number:** the eval text overlaps the SAE's training
text (in-sample), and **mean-ablation is a very destructive floor** which makes
the denominator large and the percentage flattering. So 92.3% is a best-case,
in-distribution figure.

### 4.3 Reading features off: max-activating examples

Pick a dictionary feature, find the tokens where it fires hardest
(`top_activating`), read what they share. Measured features come out cleanly
monosemantic — e.g. *"was a little girl named Lily / boy named Tim / girl named
Sue"* (character introduction), *Doggy/Kitty* (animal companions), sad/negative
endings. That's superposition *undone*.

**Caveat:** 8 hand-picked high-firing features described by eyeballing — not a
scored, held-out interpretability measurement, and high-firing features tend to
be the *least* clean. Suggestive, not rigorous.

### 4.4 The sparsity/faithfulness frontier (phase 3)

Raise `λ` → sparser features → cleaner but lower CE-recovered (L1 0.02→0.2 takes
L0 down and CE-recovered with it). This frontier is **computed live**
(`compute_frontier` in [`phase3_sae.py`](src/phase3_sae.py)): a fresh SAE is
trained at each L1 and its real L0 / R² / CE-recovered are measured, reusing the
loaded model, the collected activations, and the already-trained operating-point
SAE so the sweep costs only one extra SAE training per L1 value. (Earlier versions
of this project hardcoded the frontier table; it is now genuinely swept, like
Phase 2's frontier.)

---

## Part 5 — The through-line (memorize this)

> **More features than dimensions** + **sparsity** → the model overlaps
> feature-directions (**superposition**) → it arranges them into regular geometry
> (pentagons, etc.) to minimize interference, spending a fixed budget ΣD = m over
> more than m features → individual neurons become **polysemantic**, so you can't
> interpret them directly → train an **SAE** with an **L1 sparsity penalty** to
> un-mix activations into an over-complete dictionary → in a **toy model you can
> grade** recovery against ground truth (MMCS) and discover that **reconstruction
> R² is a liar** → so on a **real transformer**, with no ground truth, you judge
> faithfulness **functionally** (CE-loss recovered) and read features off by
> **max-activating examples**.

Each phase justifies the next: Phase 1 creates the disease (superposition),
Phase 2 tests the cure (SAE) where you can verify it and learns which
instruments to trust, Phase 3 applies the cure and the trusted instruments where
verification is impossible.

---

## Part 6 — What to hold as "true" vs "toy artifact"

**Real, transferable truths:**

- Sparsity drives superposition; it's a phase change; capacity ΣD ≈ m is
  conserved.
- SAEs + L1 sparsity can un-mix superposed features into monosemantic ones.
- Reconstruction R²/L0 can look great while features are wrong → you need
  feature-level or functional evaluation. (The single most valuable lesson.)
- Low-dimensional superposition can be genuinely non-identifiable (the pentagon).

**Toy artifacts — don't over-generalize:**

- MMCS = 1.000 in "clean" is partly because the toy's `h = Wx` is *exactly* the
  SAE's assumed generative model.
- R² ≈ 1 everywhere is amplified by the toy's 6–8 dimensions; real R² doesn't
  trivially saturate.
- Every single-seed number carries a ±0.06–0.08 seed error bar — treat them as
  "≈0.9," not exact.
- Phase-3's 92.3% is in-sample against a generous mean-ablation floor. (The
  frontier is now computed live rather than hardcoded, but the CE-recovered
  numbers along it inherit the same in-sample / generous-floor caveats.)

---

## Appendix — L0, L1, L2 norms (and why the SAE uses each)

A "norm" measures the size of a vector `x = (x₁, …, xₙ)`. Three matter here, and
they answer different questions.

**L2 — "length"** (ordinary geometric / Euclidean distance):

    ‖x‖₂ = √(x₁² + x₂² + … + xₙ²)

The straight-line length you'd measure with a ruler (Pythagoras in n dims). This
is what "distance between two vectors" normally means, and what the reconstruction
error `‖h − ĥ‖²` is built from (squaring gives sum-of-squared-errors = MSE). Big
entries dominate because they're squared, so L2 punishes large deviations hard.

**L1 — "sum of absolute values"** (taxicab / Manhattan distance):

    ‖x‖₁ = |x₁| + |x₂| + … + |xₙ|

Add up magnitudes, no squaring. "Manhattan" because it's how far you walk on a
grid of streets — no diagonal shortcuts. In the SAE this is the sparsity penalty
`λ‖f‖₁`.

**L0 — "count of nonzeros"** (named a norm by analogy; it isn't really one):

    ‖x‖₀ = #{ i : xᵢ ≠ 0 }

It ignores magnitudes entirely and just counts how many entries are "on." For an
SAE, **L0 = the number of active features per input** — exactly the thing we want
small.

### Why the SAE wants low L0 but *optimizes* L1

What we truly want is **low L0** (few active features). But L0 is useless as a
training loss:

- It's a **step function** — nudging a feature from 0.001 to 0.002 doesn't change
  the count, so its gradient is zero almost everywhere. Gradient descent gets no
  signal. (It's also NP-hard to optimize directly.)

So we use **L1 as a differentiable stand-in for L0**. The magic of L1 is that
minimizing it drives entries to *exactly* zero (unlike L2). Intuition — take a
feature at value 0.1 that contributes little to reconstruction:

- **L1 penalty** `λ|f|`: gradient is a constant `λ` toward 0, *no matter how
  small f gets* → pushed all the way to 0 → **sparse**.
- **L2 penalty** `λf²`: gradient is `2λf`, which *shrinks as f shrinks* → the push
  weakens near zero and it settles at small-but-nonzero → **small, not sparse.**

Geometrically: L1's "diamond" has corners on the axes, so the constrained optimum
lands *on* an axis (some coordinates exactly zero); L2's "circle" has no corners,
so its optimum sits slightly off every axis. L1 is the convex relaxation of L0 —
the closest thing to "count of nonzeros" that gradient descent can optimize.

### All three in the code ([`sae.py`](src/sae.py))

- **L2** — reconstruction: `((h - h_hat) ** 2).sum(-1).mean()`
- **L1** — the trainable penalty: `l1_coeff * f.abs().sum(-1).mean()`
- **L0** — reported, not optimized: `(f > 1e-6).float().sum(-1).mean()`

| Norm | Formula | Question | Role in SAE |
|---|---|---|---|
| **L2** | √Σxᵢ² | How long / how far off? | Reconstruction error (MSE) |
| **L1** | Σ\|xᵢ\| | Total magnitude? | Sparsity penalty (trainable) |
| **L0** | #{xᵢ≠0} | How many are on? | The sparsity we actually want |

---

## Reference

Elhage, Hume, Olsson, et al., *Toy Models of Superposition*, Transformer Circuits
Thread, 2022. https://transformer-circuits.pub/2022/toy_model/index.html
