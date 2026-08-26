# Toy Models of Superposition — and recovering features with SAEs

A from-scratch, three-phase interpretability project:

1. **Create** superposition in a tiny toy model and characterise it (reproducing
   Elhage et al. 2022, [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)).
2. **Recover** the hidden features with a sparse autoencoder (SAE) and *grade*
   the recovery against ground truth — the thing you cannot do on a real model.
3. **Scale up** to a real transformer (TinyStories-1M): train an SAE on its
   residual stream, measure how faithful it is, and read off interpretable
   features.

## What this is — and what it isn't

This is a **learning project, not new research.** It re-creates results that were
already published — mainly Elhage et al.'s *Toy Models of Superposition* (2022) —
and trains a sparse autoencoder on top to pull the features back apart. The goal
was to understand these ideas by building them from scratch, and to be able to
check the SAE against known answers. That's it.

**Nothing here is novel.** Every number in this repo reproduces prior work; none
of it is a new finding. Even the most interesting thing it shows — that an SAE's
reconstruction score can look near-perfect while the features it found are wrong —
is already well understood in the field, and by now has standard benchmarks built
around it. So treat this as a clean, honest walk-through of known results, not a
contribution. If you want to know where the real open questions are, the
[note at the end](#open-questions--where-this-goes-next) points at them.

---

Everything is written from scratch in raw PyTorch (the toy model and the SAE are
each ~60 lines), and phases 1–2 run in seconds on a CPU. Phase 3 also runs on
CPU thanks to the tiny model.

---

## The one idea (phase 1)
> Too many features + too few dimensions → the model overlaps them in shared
> directions (**superposition**) → this is only worth it when features are
> **sparse** (collisions are rare) → it spaces the directions into regular
> geometric shapes to minimise interference → individual neurons become
> **polysemantic** → which is exactly why we later need **SAEs** to recover the
> real features.

---

## Results at a glance

| Phase | What we showed | Headline number |
|---|---|---|
| 1 | Sparsity drives superposition (dense→PCA, sparse→pentagon) | `sum Dᵢ` pinned to `n_hidden`; per-feature D → 2/5 |
| 1 | Representation is a **phase change**, not gradual | # features represented steps 2→3→4→5 with sparsity |
| 2 | SAE recovers ground-truth features when superposition is moderate+sparse | **MMCS 1.000** (16 feats in 8 dims) |
| 2 | Recovery **fails** when superposition is dense/low-dim | pentagon MMCS 0.91; dense precision **0.24** |
| 2 | **Reconstruction R² is a near-useless quality signal** | R²≈1.000 even where features are garbage |
| 3 | SAE on a real transformer is faithful and interpretable | **92.3% CE-loss recovered**, L0≈12.5 |
| 3 | Sparser features cost faithfulness (the L1 frontier) | L1 0.02→0.2: L0 70→7, CE recovered 98%→85% |

---

## Phase 1 — creating and measuring superposition

A single tied weight matrix `W` (`[m, n]`, `m < n`) plus a ReLU:

```
x  →  W x  →  ReLU( Wᵀ(Wx) + b )  →  x̂
```

Data: `n` independent features, each 0 with prob `1 − feature_prob`, else
`Uniform[0,1]`. `importance[i] = decay**i` weights the reconstruction loss so
some features matter more. Trained with importance-weighted MSE, Adam.

Because the model has fewer dimensions than features, it must **choose**:
- **dense features** → keep the `m` most important, orthogonal, drop the rest = **PCA**;
- **sparse features** → pack *all* of them into overlapping directions = **superposition**.

Everything we care about is literally the columns of `W`: column `i` is the
direction feature `i` is stored along, and the Gram matrix `WᵀW` is the
interference between features.

**Four experiments** (`src/experiments.py`):
- `sweep` — feature geometry (arrows) + Gram matrix across sparsity. → `sparsity_sweep.png`
- `phase` — # features represented vs sparsity; each feature switches on at its
  own critical sparsity, ordered by importance. → `phase_change.png`
- `dim` — the **dimensions-per-feature** metric (`src/metrics.py`): total
  dimensionality `∑ Dᵢ` stays pinned to `n_hidden` while per-feature `Dᵢ` slides
  from 1 (dedicated dimension) to 2/5 (a pentagon). The "sticky" fractions are
  the geometry, numerically. → `dimensionality.png`
- `nhidden` — grow the bottleneck; total dimensionality rides `y = n_hidden` and
  more features become representable. → `n_hidden_sweep.png`

## Phase 2 — recovering features with an SAE, and grading it

Train an over-complete sparse autoencoder (`src/sae.py`) on the toy model's
hidden activations. Because we know the true feature directions (columns of
`W`), recovery is *graded* by cosine similarity.

- **clean** (16 features in 8 dims, very sparse): recovers **all 16 (MMCS
  1.000)** and lets spare dictionary slots go dead — it discovers the true
  feature count on its own. → `sae_recovery_clean.png`
- **pentagon** (5 in 2): only **partial** (MMCS ≈ 0.91). In 2D the directions
  are 72° apart, so a co-activation of two neighbours is indistinguishable from
  a single intermediate feature — genuinely non-identifiable. → `sae_recovery_pentagon.png`

**How good is the SAE?** (`src/eval_sae.py`) A full scorecard (R²/FVU, L0 vs true
active count, dead fraction, MMCS, coverage, precision, faithfulness), the
L0-vs-reconstruction frontier (`sae_frontier.png`), and a clean/dense/pentagon
comparison (`sae_regime_compare.png`).

> **Key lesson:** reconstruction R² is ≈1.000 in *every* regime — including the
> dense case where only **24% of live features are real** (precision) and
> faithfulness is 0.70. **Reconstruction quality is a near-useless measure of
> whether an SAE found the right features.** The failure is only visible because
> the toy setting has ground truth. This is why SAE evaluation moved beyond the
> reconstruction/L0 frontier toward feature-level checks.

## Phase 3 — SAE on a real transformer (TinyStories-1M)

Load `roneneldan/TinyStories-1M` (a tiny GPT-Neo, d_model≈64), collect
residual-stream activations at layer 4 over a slice of TinyStories text
(`src/transformer_acts.py`), and train an SAE on them (`src/phase3_sae.py`). No
ground truth now, so we use the real-LLM metrics:

- **CE-loss recovered** — splice the SAE reconstruction back into the model and
  measure how much next-token loss is preserved vs mean-ablation:
  `recovered = 1 − (CE_SAE − CE_clean) / (CE_ablate − CE_clean)`.
  At L1=0.1 (L0≈12.5): **92.3% recovered**, R²≈0.93, CE 2.38→2.85 vs 8.42 ablated.
- **Max-activating examples** — read features off by the tokens that fire them.
  Recovered clean, monosemantic features: *"not X **anymore**"* (relief),
  *"but it was too **late**"*, a *sadness* feature, *"Once upon a time"* (story
  openings), *"Woof"*/animal sounds, *"Mr."*. → `phase3_sae.png`
- **Sparsity/faithfulness frontier** — sweeping L1 (live: a fresh SAE trained
  and CE-scored at each L1, reusing the loaded model/activations) trades sparsity
  for fidelity. → `phase3_frontier.png`

---

## Layout
```
src/config.py         # all hyperparameters (dataclass)
src/data.py           # synthetic sparse-feature generator + importance weights
src/model.py          # the toy model (tied W + ReLU), from scratch
src/train.py          # importance-weighted training loop
src/plot.py           # feature-geometry arrows + Gram-matrix heatmap
src/metrics.py        # feature-dimensionality metric (dimensions per feature)
src/experiments.py    # phase 1: sweep / phase / dim / nhidden
src/sae.py            # the sparse autoencoder + training loop, from scratch
src/sae_experiment.py # phase 2: train SAE on toy activations + GRADE recovery
src/eval_sae.py       # phase 2: scorecard / frontier / regime comparison
src/transformer_acts.py  # phase 3: load TinyStories-1M, collect residual activations
src/phase3_sae.py        # phase 3: train SAE + CE-recovered + feature readout
figures/              # all saved plots (11 figures)
requirements.txt      # pinned deps (torch/numpy/matplotlib; transformers for phase 3)
```

## Setup & reproduce
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# phase 1 — superposition
.venv/bin/python src/train.py                   # one config, print the Gram matrix
.venv/bin/python src/experiments.py sweep       # geometry + Gram across sparsity
.venv/bin/python src/experiments.py phase       # the phase change
.venv/bin/python src/experiments.py dim         # dimensions-per-feature
.venv/bin/python src/experiments.py nhidden     # grow the bottleneck

# phase 2 — SAE feature recovery + evaluation
.venv/bin/python src/sae_experiment.py clean     # 16 in 8 -> MMCS 1.000
.venv/bin/python src/sae_experiment.py pentagon  # 5 in 2  -> partial (hard)
.venv/bin/python src/eval_sae.py scorecard       # full metric suite
.venv/bin/python src/eval_sae.py frontier        # L0 vs reconstruction
.venv/bin/python src/eval_sae.py compare         # clean vs dense vs pentagon

# phase 3 — SAE on a real transformer (downloads model + corpus on first run, cached in .cache/)
.venv/bin/python src/phase3_sae.py
```
CPU-only is fine for everything. Phase 3 downloads TinyStories-1M and a text
slice from HuggingFace on first run (cached under `.cache/`, not shipped).

## Figures (`figures/`)
| file | phase | shows |
|---|---|---|
| `sparsity_sweep.png` | 1 | feature-direction geometry + Gram matrix across sparsity |
| `phase_change.png` | 1 | # features represented vs sparsity (the phase change) |
| `dimensionality.png` | 1 | per-feature `Dᵢ` → sticky fractions; total `∑Dᵢ = n_hidden` |
| `n_hidden_sweep.png` | 1 | capacity vs bottleneck size |
| `sae_recovery_clean.png` | 2 | SAE recovers all 16 features (MMCS 1.000) |
| `sae_recovery_pentagon.png` | 2 | partial recovery in 2D (overlay + grades) |
| `sae_frontier.png` | 2 | L0-vs-reconstruction Pareto, coloured by MMCS |
| `sae_regime_compare.png` | 2 | clean/dense/pentagon side by side (R² lies) |
| `phase3_sae.png` | 3 | feature firing-rate histogram + CE-loss recovered |
| `phase3_frontier.png` | 3 | sparsity/faithfulness trade-off (L1 sweep) |

---

## Glossary (terms used throughout)
- **L2 / L1 / L0 norms** — L2 = length `√Σxᵢ²`; L1 = `Σ|xᵢ|`; L0 = count of
  nonzero entries. For an SAE, **L0 = # active features per input**.
- **L1 penalty** — differentiable stand-in for L0; added to the loss to push most
  feature activations to zero (the sparsity pressure). `l1_coeff` is the dial.
- **MSE / reconstruction loss** — `‖h − ĥ‖²`; how badly the SAE rebuilds an activation.
- **CE (cross-entropy)** — the next-token prediction loss (lower = better).
- **FVU / R²** — fraction of variance unexplained / explained; `R² = 1 − FVU`.
- **Cosine similarity** — cos of the angle between two vectors; compares *direction* only.
- **MMCS** — mean (over true features) of the max cosine to any dictionary direction.
- **Ablation** — deleting information to measure its importance; *mean-ablation*
  replaces an activation with the dataset average.
- **CE-loss recovered** — of the damage full ablation would do, how much the SAE avoids.
- **Superposition** — storing more feature-directions than there are dimensions, by overlapping them.
- **Feature / direction** — a concept the model represents, stored as a direction in activation space.
- **Residual stream** — a transformer's main highway vector; width = `d_model`.
- **Monosemantic / polysemantic** — one clean meaning vs many unrelated meanings crammed together.
- **Dictionary / over-complete** — the SAE's learned set of directions; "over-complete" = wider than the input.
- **Dead / alive feature** — a dictionary slot that never / sometimes fires.
- **Gram matrix** — `WᵀW`; diagonal = each feature's represented-ness, off-diagonal = interference.

---

## Limitations (honest)
- **Tiny everything** — 1M-param model, 1024-feature dictionary, 15k steps,
  ~200k activations. This is easy mode.
- **Interpretability was eyeballed, not scored** — features named by reading
  max-activating tokens, not via automated interpretability.
- **No baselines** — we didn't compare the SAE against PCA or a non-sparse
  autoencoder, and didn't quantify feature splitting.
- **Single-seed SAEs** — SAE training is seed-sensitive; phase-2/3 SAE runs are
  not yet averaged over seeds (phase-1 sweeps are).
- **Train/eval overlap** — phase 3 trains and evaluates on overlapping text.

## Open questions / where this goes next
This project stops at reproduction. Turning it into something that could say
anything *new* would mean going after questions the field hasn't settled — the
ground-truth toy setup here is a decent starting point for a few of them:

1. **A sharp question.** e.g. *"How does SAE feature recovery degrade as
   superposition density increases?"* (extend clean/dense/pentagon into a law
   with error bars), or *"Do TopK / Gated / JumpReLU SAEs recover ground-truth
   toy features better than vanilla-L1 SAEs?"*
2. **Modern SAE architectures.** Implement TopK, Gated, JumpReLU and benchmark
   them on the ground-truth toy model — the toy setting's known features are an
   edge real-model comparisons lack.
3. **Automated interpretability.** LLM writes a feature explanation from
   top-activating examples, then predicts held-out activations from it; score the
   correlation. Report the *distribution* of interpretability scores.
4. **Baselines & controls.** PCA and dense-autoencoder baselines; quantify
   feature splitting as dictionary width grows.
5. **Statistical rigour.** Multiple seeds + error bars everywhere; measure
   whether the same features are recovered across seeds.
6. **Scale.** GPT-2 small on a real corpus (1–100M tokens), larger dictionaries —
   the point where GPU becomes worth requesting.
7. **Held-out evaluation** and full reproducibility (configs, logged
   hyperparameters, one script per figure).

## Reference
Elhage, Hume, Olsson, et al., *Toy Models of Superposition*, Transformer
Circuits Thread, 2022. https://transformer-circuits.pub/2022/toy_model/index.html
