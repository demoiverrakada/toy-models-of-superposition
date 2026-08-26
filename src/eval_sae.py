"""How good is the SAE? A full scorecard + the sparsity/reconstruction frontier.

MMCS (direction recovery) is only one axis. A trained SAE is judged on:

  reconstruction   R^2 / FVU        -- does h_hat rebuild the activation?
  sparsity         L0               -- avg # active features per input
                                       (and does it match the TRUE active count?)
  dictionary use   dead fraction    -- slots that never fire (wasted)
  recovery         MMCS, coverage   -- true features matched by an alive dict dir
  precision        spurious frac    -- alive dict dirs that match NO true feature
  faithfulness     act. correlation -- does f track the true feature magnitude?

The single most informative view is the L0-vs-FVU frontier: sweep the L1 penalty
and plot the trade-off. A good SAE sits on the lower-left knee (sparse AND
faithful). We mark where our chosen L1 lands and colour by MMCS.

Run:  python eval_sae.py            # scorecard for the clean SAE
      python eval_sae.py frontier   # + sweep L1 -> figures/sae_frontier.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config
from data import generate_batch
from sae import SAE, train_sae
from sae_experiment import grade
from train import train

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
EPS = 1e-6


def collect(model, cfg, n_batches=128, seed=1234):
    """Return (h, x): hidden activations and the TRUE feature activations."""
    gen = torch.Generator(device=cfg.device).manual_seed(seed)
    hs, xs = [], []
    with torch.no_grad():
        for _ in range(n_batches):
            x = generate_batch(cfg, gen)
            xs.append(x)
            hs.append(x @ model.W.T)
    return torch.cat(hs), torch.cat(xs)


def evaluate(model, sae, h, x):
    """Compute the full metric suite for a trained SAE."""
    with torch.no_grad():
        f = sae.encode(h)
        h_hat = sae.decode(f)

        # reconstruction
        resid = ((h - h_hat) ** 2).sum().item()
        total = ((h - h.mean(0)) ** 2).sum().item()
        fvu = resid / total
        r2 = 1 - fvu

        # sparsity: recovered vs true active count
        l0 = (f > EPS).float().sum(-1).mean().item()
        true_l0 = (x > EPS).float().sum(-1).mean().item()

        # dictionary usage
        fire_rate = (f > EPS).float().mean(0)
        alive = fire_rate > 1e-4
        dead_frac = 1 - alive.float().mean().item()

        # recovery vs ground truth
        cos, best_cos, best_idx, represented = grade(
            model.W.detach(), sae.W_dec.detach(), fire_rate)
        mmcs = best_cos[represented].mean().item()
        coverage = (best_cos[represented] >= 0.9).float().mean().item()

        # precision: does each ALIVE dict dir match some represented true feature?
        true_dirs = (model.W.detach() / model.W.detach().norm(dim=0, keepdim=True).clamp_min(EPS))
        true_dirs = true_dirs[:, represented].T                    # [n_repr, m]
        dict_dirs = sae.W_dec.detach()[alive]                      # [n_alive, m]
        dict_best = (dict_dirs @ true_dirs.T).max(dim=1).values    # [n_alive]
        precision = (dict_best >= 0.9).float().mean().item()

        # faithfulness: correlation of recovered activation with true magnitude,
        # for each represented feature matched to its best alive dict element
        corrs = []
        rep_idx = represented.nonzero(as_tuple=True)[0]
        for i in rep_idx.tolist():
            k = best_idx[i].item()
            fk, xi = f[:, k], x[:, i]
            if fk.std() > EPS and xi.std() > EPS:
                c = torch.corrcoef(torch.stack([fk, xi]))[0, 1].item()
                corrs.append(c)
        act_corr = float(np.mean(corrs)) if corrs else float("nan")

    return dict(r2=r2, fvu=fvu, l0=l0, true_l0=true_l0, dead_frac=dead_frac,
                mmcs=mmcs, coverage=coverage, precision=precision,
                act_corr=act_corr, n_alive=int(alive.sum()),
                n_repr=int(represented.sum()))


def scorecard(n_features=16, n_hidden=8, feature_prob=0.008,
              dict_size=32, l1_coeff=0.015, sae_steps=25_000):
    cfg = Config(n_features=n_features, n_hidden=n_hidden,
                 feature_prob=feature_prob, steps=12_000)
    model = train(cfg, verbose=False)
    h, x = collect(model, cfg)
    sae = SAE(d_in=n_hidden, dict_size=dict_size)
    train_sae(sae, h, l1_coeff=l1_coeff, steps=sae_steps, verbose=False)
    m = evaluate(model, sae, h, x)

    print(f"\n===== SAE scorecard  ({n_features} feats -> {n_hidden} dims, "
          f"L1={l1_coeff}) =====")
    print(f"  reconstruction R^2        : {m['r2']:.4f}   (FVU {m['fvu']:.4f})")
    print(f"  sparsity L0 (recovered)   : {m['l0']:.2f}   vs true active count "
          f"{m['true_l0']:.2f}")
    print(f"  dead dictionary fraction  : {m['dead_frac']:.1%}   "
          f"({m['n_alive']} alive / {dict_size})")
    print(f"  recovery MMCS             : {m['mmcs']:.3f}")
    print(f"  coverage (true feats>=.9) : {m['coverage']:.1%}   "
          f"of {m['n_repr']} represented")
    print(f"  precision (dict dirs>=.9) : {m['precision']:.1%}   "
          f"(alive dirs that are real features)")
    print(f"  faithfulness (act. corr)  : {m['act_corr']:.3f}   "
          f"(recovered f vs true magnitude)")


def frontier(n_features=16, n_hidden=8, feature_prob=0.008, dict_size=32,
             l1_grid=(0.002, 0.005, 0.01, 0.015, 0.03, 0.06, 0.1),
             chosen=0.015, sae_steps=15_000):
    cfg = Config(n_features=n_features, n_hidden=n_hidden,
                 feature_prob=feature_prob, steps=12_000)
    model = train(cfg, verbose=False)
    h, x = collect(model, cfg)

    rows = []
    for l1 in l1_grid:
        sae = SAE(d_in=n_hidden, dict_size=dict_size)
        train_sae(sae, h, l1_coeff=l1, steps=sae_steps, verbose=False)
        m = evaluate(model, sae, h, x)
        rows.append((l1, m))
        print(f"L1={l1:6.3f}  L0={m['l0']:.2f}  FVU={m['fvu']:.4f}  "
              f"MMCS={m['mmcs']:.3f}  dead={m['dead_frac']:.0%}")

    l0s = [m["l0"] for _, m in rows]
    fvus = [m["fvu"] for _, m in rows]
    mmcs = [m["mmcs"] for _, m in rows]
    l1s = [l1 for l1, _ in rows]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(l0s, fvus, c=mmcs, cmap="viridis", s=120,
                    vmin=0.6, vmax=1.0, zorder=3, edgecolor="k")
    ax.plot(l0s, fvus, "-", color="gray", alpha=0.5, zorder=1)
    for l1, l0, fvu in zip(l1s, l0s, fvus):
        ax.annotate(f"L1={l1:g}", (l0, fvu), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    # mark true active count and the chosen L1
    true_l0 = (x > EPS).float().sum(-1).mean().item()
    ax.axvline(true_l0, ls=":", color="crimson", lw=1)
    ax.text(true_l0, max(fvus), f" true L0 = {true_l0:.2f}", color="crimson", fontsize=9)
    ci = l1s.index(chosen)
    ax.scatter([l0s[ci]], [fvus[ci]], s=320, facecolor="none",
               edgecolor="crimson", lw=2, zorder=4, label=f"our SAE (L1={chosen})")

    ax.set_xlabel("sparsity  L0  (avg # active features per input)")
    ax.set_ylabel("reconstruction error  FVU  (lower = better)")
    ax.set_title("SAE quality frontier: sparsity vs reconstruction (colour = MMCS)")
    ax.legend(loc="upper right")
    fig.colorbar(sc, label="MMCS (feature recovery)")
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "sae_frontier.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


# --------------------------------------------------------------------------
# Side-by-side: run the SAME suite on an easy, a dense, and a low-dim regime.
# Same L1 for all three so the comparison is fair; only the superposition
# geometry differs.
# --------------------------------------------------------------------------

REGIMES = [
    dict(tag="clean\n(16 in 8, sparse)",  n_features=16, n_hidden=8,
         feature_prob=0.008, dict_size=32),
    dict(tag="dense\n(20 in 6)",           n_features=20, n_hidden=6,
         feature_prob=0.01,  dict_size=48),
    dict(tag="pentagon\n(5 in 2)",         n_features=5,  n_hidden=2,
         feature_prob=0.05,  dict_size=16),
]


def _run_regime(r, l1_coeff, sae_steps):
    cfg = Config(n_features=r["n_features"], n_hidden=r["n_hidden"],
                 feature_prob=r["feature_prob"], steps=12_000)
    model = train(cfg, verbose=False)
    h, x = collect(model, cfg)
    sae = SAE(d_in=r["n_hidden"], dict_size=r["dict_size"])
    train_sae(sae, h, l1_coeff=l1_coeff, steps=sae_steps, verbose=False)
    return evaluate(model, sae, h, x)


def compare(l1_coeff=0.015, sae_steps=20_000):
    results = []
    for r in REGIMES:
        m = _run_regime(r, l1_coeff, sae_steps)
        results.append((r, m))
        print(f"[{r['tag'].splitlines()[0]}] done: R2={m['r2']:.3f} "
              f"MMCS={m['mmcs']:.3f} precision={m['precision']:.2f} "
              f"faith={m['act_corr']:.3f}")

    labels = [r["tag"].replace("\n", " ") for r, _ in results]
    print("\n" + "=" * 78)
    print(f"{'metric':<26}" + "".join(f"{l:<18}" for l in labels))
    print("-" * 78)
    def row(name, key, fmt):
        print(f"{name:<26}" + "".join(f"{fmt(m[key]):<18}" for _, m in results))
    row("reconstruction R^2",   "r2",        lambda v: f"{v:.4f}")
    row("recovery MMCS",        "mmcs",      lambda v: f"{v:.3f}")
    row("coverage (>=.9)",      "coverage",  lambda v: f"{v:.0%}")
    row("precision (>=.9)",     "precision", lambda v: f"{v:.0%}")
    row("faithfulness (corr)",  "act_corr",  lambda v: f"{v:.3f}")
    row("dead fraction",        "dead_frac", lambda v: f"{v:.0%}")
    print("=" * 78)

    # grouped bar chart of the quality metrics (all in [0,1], higher = better)
    metrics = [("MMCS", "mmcs"), ("coverage", "coverage"),
               ("precision", "precision"), ("faithfulness", "act_corr"),
               ("R^2", "r2")]
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["seagreen", "darkorange", "crimson"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (r, m) in enumerate(results):
        vals = [max(0.0, m[k]) for _, k in metrics]
        ax.bar(x + (i - 1) * width, vals, width,
               label=r["tag"].replace("\n", " "), color=colors[i])
    ax.axhline(1.0, ls="--", color="gray", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score (higher = better)")
    ax.set_title(f"SAE quality across superposition regimes (same L1={l1_coeff})")
    ax.legend(loc="lower left", fontsize=9)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "sae_regime_compare.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "scorecard"
    if which == "scorecard":
        scorecard()
    elif which == "frontier":
        scorecard()
        frontier()
    elif which == "compare":
        compare()
    else:
        raise SystemExit("usage: python eval_sae.py [scorecard|frontier|compare]")
