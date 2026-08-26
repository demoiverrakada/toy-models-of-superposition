"""Experiment 1: the sparsity sweep -- the paper's headline result.

Train the SAME toy model (n_features=5, n_hidden=2) across a range of feature
probabilities, from dense (feature_prob ~ 1: every feature almost always on)
to very sparse (feature_prob ~ 0.01). For each, plot the learned feature
geometry and the Gram matrix.

What you should see, left (dense) to right (sparse):
  - Dense:  only n_hidden=2 features survive, orthogonal -> the model behaves
            like PCA, keeping the 2 most important features and dropping the rest.
  - Sparse: all 5 features get represented, packed into overlapping directions
            that space themselves out into a regular pentagon-like arrangement
            -> superposition.

Run:  python experiments.py
Saves: figures/sparsity_sweep.png
"""

import os

import matplotlib.pyplot as plt

from config import Config
from plot import plot_feature_geometry, plot_gram
from train import train

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def sparsity_sweep():
    feature_probs = [0.8, 0.3, 0.1, 0.05, 0.02]

    fig, axes = plt.subplots(2, len(feature_probs), figsize=(3 * len(feature_probs), 6))

    for j, p in enumerate(feature_probs):
        cfg = Config(n_features=5, n_hidden=2, feature_prob=p, steps=8000)
        print(f"\n=== feature_prob={p} (sparsity={cfg.sparsity:.2f}) ===")
        model = train(cfg, log_every=4000, verbose=True)

        plot_feature_geometry(
            model, axes[0, j],
            title=f"prob={p}\n(sparsity={cfg.sparsity:.2f})",
        )
        im = plot_gram(model, axes[1, j], title="W$^T$W")

    axes[0, 0].set_ylabel("feature geometry", fontsize=11)
    axes[1, 0].set_ylabel("interference (Gram)", fontsize=11)
    fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.02, pad=0.02)
    fig.suptitle(
        "Sparsity drives superposition: dense (left) -> PCA-like, "
        "sparse (right) -> superposition",
        fontsize=13,
    )

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "sparsity_sweep.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


# --------------------------------------------------------------------------
# Experiment 2: the phase change -- quantify "how many features are actually
# represented" as a function of sparsity, instead of eyeballing arrow lengths.
#
# We sweep feature_prob over a fine range and, for each value, train several
# seeds and read off each feature's representation strength = its Gram diagonal
# ||W_i||^2. A feature counts as "represented" once that exceeds a threshold.
#
# Two panels:
#   left  -- number of features represented vs sparsity (the aggregate curve;
#            steps up from n_hidden -> n_features as sparsity rises).
#   right -- per-feature ||W_i||^2 vs sparsity. Each feature switches on at its
#            OWN critical sparsity, and (because of the importance ordering)
#            the more important features switch on first. The sharp knees are
#            the phase transitions.
#
# We use a steeper importance decay here so the features are clearly ranked
# and their transitions stagger visibly.
# --------------------------------------------------------------------------

REPRESENTED_THRESHOLD = 0.5  # ||W_i||^2 above this => feature is represented


def phase_change(n_features=6, n_hidden=2, n_seeds=3, n_points=16,
                 importance_decay=0.7, steps=6000):
    import numpy as np

    # feature_prob from 0.5 (fairly dense) down to 0.01 (very sparse), log-spaced
    probs = np.logspace(np.log10(0.5), np.log10(0.01), n_points)

    # norms[p, feature] = mean over seeds of ||W_feature||^2 at feature_prob p
    norms = np.zeros((n_points, n_features))

    for pi, p in enumerate(probs):
        seed_norms = []
        for seed in range(n_seeds):
            cfg = Config(n_features=n_features, n_hidden=n_hidden,
                         feature_prob=float(p), importance_decay=importance_decay,
                         steps=steps, seed=seed)
            model = train(cfg, verbose=False)
            seed_norms.append(model.gram().diag().cpu().numpy())
        norms[pi] = np.mean(seed_norms, axis=0)
        n_repr = int((norms[pi] > REPRESENTED_THRESHOLD).sum())
        print(f"feature_prob={p:.3f} (sparsity={1-p:.3f})  "
              f"features represented: {n_repr}/{n_features}")

    x = 1.0 / probs  # 1/feature_prob: larger = sparser (paper's x-axis)
    n_repr_curve = (norms > REPRESENTED_THRESHOLD).sum(axis=1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

    axL.plot(x, n_repr_curve, "o-", color="crimson")
    axL.axhline(n_hidden, ls="--", color="gray", lw=1)
    axL.text(x[0], n_hidden + 0.1, f"n_hidden = {n_hidden}", color="gray", fontsize=9)
    axL.set_xscale("log")
    axL.set_xlabel("1 / feature_prob   (sparser →)")
    axL.set_ylabel("# features represented")
    axL.set_title("Aggregate: features represented vs sparsity")

    colors = plt.cm.viridis(np.linspace(0, 1, n_features))
    for f in range(n_features):
        axL_imp = importance_decay ** f
        axR.plot(x, norms[:, f], "o-", color=colors[f],
                 label=f"feat {f} (imp={axL_imp:.2f})")
    axR.axhline(REPRESENTED_THRESHOLD, ls=":", color="gray", lw=1)
    axR.set_xscale("log")
    axR.set_xlabel("1 / feature_prob   (sparser →)")
    axR.set_ylabel("representation strength  $\\|W_i\\|^2$")
    axR.set_title("Per-feature: each switches on at its own critical sparsity")
    axR.legend(fontsize=8)

    fig.suptitle("The phase change: sparsity flips features from 'dropped' to "
                 "'represented'", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "phase_change.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


# --------------------------------------------------------------------------
# Experiment 3: dimensions-per-feature vs sparsity.
#
# Instead of "is feature i represented (yes/no)", measure D_i -- the fraction
# of a dimension feature i occupies (see metrics.py). This exposes the GEOMETRY
# numerically:
#   left  -- per-feature D_i vs sparsity. Dense: a couple of features sit at
#            D=1 (dedicated dimensions), the rest at 0. Sparse: all features
#            drop onto the same low value (2/5 = 0.4 => a pentagon in 2D).
#   right -- total dimensionality sum_i D_i vs sparsity. It hugs n_hidden
#            throughout: the model always spends its full 2-dimensional budget,
#            just over more or fewer features. THAT is superposition in a number.
# --------------------------------------------------------------------------

def dimensionality_sweep(n_features=5, n_hidden=2, n_seeds=3, n_points=16,
                         importance_decay=0.9, steps=6000):
    import numpy as np
    from metrics import feature_dimensionality

    probs = np.logspace(np.log10(0.7), np.log10(0.01), n_points)
    D = np.zeros((n_points, n_features))   # per-feature dimensionality
    for pi, p in enumerate(probs):
        seed_D = []
        for seed in range(n_seeds):
            cfg = Config(n_features=n_features, n_hidden=n_hidden,
                         feature_prob=float(p), importance_decay=importance_decay,
                         steps=steps, seed=seed)
            model = train(cfg, verbose=False)
            seed_D.append(feature_dimensionality(model.W.detach()).cpu().numpy())
        D[pi] = np.mean(seed_D, axis=0)
        print(f"feature_prob={p:.3f} (sparsity={1-p:.3f})  "
              f"sum D={D[pi].sum():.2f}  per-feature D={np.round(D[pi],2)}")

    x = 1.0 / probs
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

    colors = plt.cm.viridis(np.linspace(0, 1, n_features))
    for f in range(n_features):
        axL.plot(x, D[:, f], "o-", color=colors[f], label=f"feat {f}")
    for y, name in [(1.0, "1 (dedicated dim)"), (0.5, "1/2 (antipodal)"),
                    (2 / 5, "2/5 (pentagon)")]:
        axL.axhline(y, ls=":", color="gray", lw=1)
        axL.text(x[-1], y + 0.02, name, fontsize=8, color="gray", ha="right")
    axL.set_xscale("log")
    axL.set_ylim(-0.05, 1.15)
    axL.set_xlabel("1 / feature_prob   (sparser →)")
    axL.set_ylabel("dimensionality $D_i$")
    axL.set_title("Per-feature: geometry shows up as sticky fractions")
    axL.legend(fontsize=8, loc="center right")

    axR.plot(x, D.sum(axis=1), "o-", color="crimson")
    axR.axhline(n_hidden, ls="--", color="gray", lw=1)
    axR.text(x[0], n_hidden + 0.03, f"n_hidden = {n_hidden}", color="gray", fontsize=9)
    axR.set_xscale("log")
    axR.set_ylim(0, n_hidden + 0.5)
    axR.set_xlabel("1 / feature_prob   (sparser →)")
    axR.set_ylabel("total dimensionality  $\\sum_i D_i$")
    axR.set_title("Total capacity used is ~constant (= n_hidden)")

    fig.suptitle("Dimensions-per-feature: a fixed capacity spread over more "
                 "features as sparsity rises", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "dimensionality.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


# --------------------------------------------------------------------------
# Experiment 4: sweep n_hidden -- watch the plateau move.
#
# Fix a generous feature set (n_features=10) at high sparsity, and vary the
# bottleneck size m = n_hidden from 1..8. As capacity grows, the model can
# represent more features (and its total dimensionality sum_i D_i tracks m).
# --------------------------------------------------------------------------

def n_hidden_sweep(n_features=10, feature_prob=0.03, n_seeds=3,
                   hiddens=(1, 2, 3, 4, 5, 6, 7, 8), steps=6000):
    import numpy as np
    from metrics import feature_dimensionality

    n_repr, total_D = [], []
    for m in hiddens:
        seed_repr, seed_sum = [], []
        for seed in range(n_seeds):
            cfg = Config(n_features=n_features, n_hidden=m,
                         feature_prob=feature_prob, steps=steps, seed=seed)
            model = train(cfg, verbose=False)
            norms_sq = (model.W.detach() ** 2).sum(dim=0).cpu().numpy()
            seed_repr.append(int((norms_sq > REPRESENTED_THRESHOLD).sum()))
            seed_sum.append(float(feature_dimensionality(model.W.detach()).sum()))
        n_repr.append(np.mean(seed_repr))
        total_D.append(np.mean(seed_sum))
        print(f"n_hidden={m}  features represented={n_repr[-1]:.1f}/{n_features}  "
              f"sum D={total_D[-1]:.2f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(hiddens, n_repr, "o-", color="crimson", label="# features represented")
    ax.plot(hiddens, total_D, "s--", color="steelblue", label="total dimensionality $\\sum D_i$")
    ax.plot(hiddens, hiddens, ":", color="gray", label="y = n_hidden")
    ax.axhline(n_features, ls=":", color="green", lw=1)
    ax.text(hiddens[0], n_features - 0.5, f"n_features = {n_features}", color="green", fontsize=9)
    ax.set_xlabel("n_hidden (bottleneck size)")
    ax.set_ylabel("count")
    ax.set_title(f"More capacity -> more features represented "
                 f"(feature_prob={feature_prob})")
    ax.legend()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "n_hidden_sweep.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    experiments = {
        "sweep": sparsity_sweep,
        "phase": phase_change,
        "dim": dimensionality_sweep,
        "nhidden": n_hidden_sweep,
    }
    if which not in experiments:
        raise SystemExit(f"usage: python experiments.py [{'|'.join(experiments)}]")
    experiments[which]()
