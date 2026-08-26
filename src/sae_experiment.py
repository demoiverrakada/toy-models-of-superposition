"""Phase 2: train an SAE on the toy model and GRADE feature recovery.

Pipeline:
  1. Train the toy model in the superposition regime (5 features -> 2D pentagon).
  2. Collect a big pool of its hidden activations h = W x.
  3. Train an over-complete SAE (dict_size > n_features) on those activations.
  4. Grade: for each TRUE feature direction (column of W, normalised), find the
     best-matching SAE dictionary direction by cosine similarity. High cosine
     for all features => the SAE recovered the ground truth.

Because the toy model has known true features, step 4 is a real grade -- the
thing you cannot do on a real LLM.

Run:  python sae_experiment.py
Saves: figures/sae_recovery.png
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config
from data import generate_batch
from sae import SAE, train_sae
from train import train

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def collect_activations(model, cfg, n_batches=64, seed=1234):
    gen = torch.Generator(device=cfg.device).manual_seed(seed)
    hs = []
    with torch.no_grad():
        for _ in range(n_batches):
            x = generate_batch(cfg, gen)      # [batch, n_features]
            hs.append(x @ model.W.T)          # [batch, n_hidden]
    return torch.cat(hs, dim=0)               # [N, n_hidden]


def grade(W_true: torch.Tensor, W_dec: torch.Tensor, fire_rate: torch.Tensor,
          alive_thresh: float = 1e-4, repr_thresh: float = 0.5):
    """W_true: [n_hidden, n_features]  (columns are true feature directions)
       W_dec:  [dict_size, n_hidden]   (rows are learned, unit-norm dict dirs)
       fire_rate: [dict_size]          (how often each dict element activates)

    Two honesty rules:
      * only match against ALIVE dict elements -- a dead direction that happens
        to point at a feature is not a recovery of it;
      * only grade features the toy model actually REPRESENTS (||W_i|| > thresh)
        -- a feature the toy model dropped has no direction to recover.

    Returns (cos matrix, best_cos per feature, best_idx per feature,
    represented mask).
    """
    norms = W_true.norm(dim=0)                                 # [n_features]
    represented = norms > repr_thresh
    true_dirs = (W_true / norms.clamp_min(1e-8)).T             # [n_features, n_hidden]
    cos = true_dirs @ W_dec.T                                  # [n_features, dict_size]
    alive = fire_rate > alive_thresh
    masked = cos.masked_fill(~alive.unsqueeze(0), -2.0)        # dead -> impossible
    best_cos, best_idx = masked.max(dim=1)
    return cos, best_cos, best_idx, represented


def sae_recovery(n_features, n_hidden, feature_prob, dict_size, l1_coeff,
                 sae_steps=25_000, toy_steps=12_000, n_batches=128,
                 tag="", overlay=False):
    """Train toy model -> collect activations -> train SAE -> grade recovery.

    overlay=True (only sensible for n_hidden==2) draws the 2D direction overlay;
    otherwise we plot the per-feature recovery bar chart.
    """
    cfg = Config(n_features=n_features, n_hidden=n_hidden,
                 feature_prob=feature_prob, steps=toy_steps)
    print(f"=== [{tag}] toy model: n_features={n_features}, n_hidden={n_hidden}, "
          f"feature_prob={feature_prob} ===")
    model = train(cfg, verbose=False)

    acts = collect_activations(model, cfg, n_batches=n_batches)
    print(f"activations: {tuple(acts.shape)}")

    print(f"=== SAE: dict_size={dict_size}, l1={l1_coeff}, steps={sae_steps} ===")
    sae = SAE(d_in=n_hidden, dict_size=dict_size)
    train_sae(sae, acts, l1_coeff=l1_coeff, steps=sae_steps, log_every=sae_steps // 3)

    with torch.no_grad():
        fire_rate = (sae.encode(acts) > 1e-6).float().mean(0)   # [dict_size]

    cos, best_cos, best_idx, represented = grade(
        model.W.detach(), sae.W_dec.detach(), fire_rate)

    r = represented
    mmcs = best_cos[r].mean().item()
    n_clean = int((best_cos[r] >= 0.95).sum())
    dead = int((fire_rate < 1e-4).sum())
    print(f"  represented by toy model: {int(r.sum())}/{n_features}")
    print(f"  MMCS (represented only)  = {mmcs:.3f}   min = {best_cos[r].min():.3f}")
    print(f"  cleanly recovered (>=.95): {n_clean}/{int(r.sum())}")
    print(f"  dead dict elements: {dead}/{dict_size}")

    if overlay:
        _plot_overlay(model, sae, fire_rate, best_cos, mmcs, tag)
    else:
        _plot_bars(best_cos, represented, mmcs, n_clean, tag)
    return mmcs


def _plot_bars(best_cos, represented, mmcs, n_clean, tag):
    r = represented.cpu().numpy()
    vals = best_cos.cpu().numpy()
    idx = np.arange(len(vals))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["seagreen" if rep else "lightgray" for rep in r]
    ax.bar(idx, vals, color=colors)
    ax.axhline(1.0, ls="--", color="gray", lw=1)
    ax.axhline(0.95, ls=":", color="crimson", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("true feature index (gray = dropped by toy model, not graded)")
    ax.set_ylabel("best cosine to an alive SAE dict direction")
    ax.set_title(f"SAE feature recovery [{tag}] -- "
                 f"MMCS={mmcs:.3f}, cleanly recovered {n_clean}/{int(r.sum())}")
    _save(fig, f"sae_recovery_{tag}.png")


def _plot_overlay(model, sae, fire_rate, best_cos, mmcs, tag):
    W_true = model.W.detach().cpu().numpy()               # [2, n_features]
    W_dec = sae.W_dec.detach().cpu().numpy()              # [dict_size, 2]
    fire = fire_rate.cpu().numpy()
    n_features = W_true.shape[1]

    fig, (axG, axB) = plt.subplots(1, 2, figsize=(12, 5.5))
    lim = 1.3
    for i in range(n_features):
        v = W_true[:, i] / (np.linalg.norm(W_true[:, i]) + 1e-8)
        axG.arrow(0, 0, v[0], v[1], head_width=0.04, length_includes_head=True,
                  color="crimson", alpha=0.9,
                  label="true feature" if i == 0 else None)
    first_alive = True
    for k in range(W_dec.shape[0]):
        alive = fire[k] > 1e-4
        axG.arrow(0, 0, W_dec[k, 0], W_dec[k, 1], head_width=0.03,
                  length_includes_head=True,
                  color="navy" if alive else "lightgray",
                  ls="-" if alive else ":", alpha=0.85 if alive else 0.4,
                  label=("SAE dict (alive)" if (alive and first_alive) else None))
        if alive:
            first_alive = False
    axG.add_patch(plt.Circle((0, 0), 1.0, fill=False, ls=":", color="gray", alpha=0.4))
    axG.set_xlim(-lim, lim); axG.set_ylim(-lim, lim); axG.set_aspect("equal")
    axG.axhline(0, color="k", lw=0.3); axG.axvline(0, color="k", lw=0.3)
    axG.set_title("Learned dictionary (navy) vs true features (red)")
    axG.legend(fontsize=9, loc="upper left")

    axB.bar(range(n_features), best_cos.cpu().numpy(), color="seagreen")
    axB.axhline(1.0, ls="--", color="gray", lw=1)
    axB.set_ylim(0, 1.05)
    axB.set_xlabel("true feature index")
    axB.set_ylabel("best cosine to an alive SAE dict direction")
    axB.set_title(f"Recovery grade (MMCS = {mmcs:.3f})")

    fig.suptitle(f"SAE on the 2D pentagon [{tag}]: low-dim superposition is "
                 "hard to un-mix", fontsize=13)
    _save(fig, f"sae_recovery_{tag}.png")


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "clean"
    if which == "clean":
        # moderate superposition + high sparsity => SAE recovers everything
        sae_recovery(n_features=16, n_hidden=8, feature_prob=0.008,
                     dict_size=32, l1_coeff=0.015, tag="clean")
    elif which == "pentagon":
        # 2D pentagon: dense low-dim superposition => only partial recovery
        sae_recovery(n_features=5, n_hidden=2, feature_prob=0.05,
                     dict_size=10, l1_coeff=0.01, tag="pentagon", overlay=True)
    else:
        raise SystemExit("usage: python sae_experiment.py [clean|pentagon]")
