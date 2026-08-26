"""Phase 3 capstone: train an SAE on TinyStories-1M's residual stream and
evaluate it the way real-LLM SAEs are evaluated (no ground truth available).

Metrics:
  reconstruction R^2 / L0 / dead fraction  -- the proxies (which we proved,
      in phase 2, can look fine while features are garbage)
  CE-loss recovered                         -- THE faithfulness metric for LLM
      SAEs: splice the SAE reconstruction back into the model and measure how
      much of the next-token prediction loss is preserved, vs mean-ablation.
  max-activating examples                   -- the payoff: read off what each
      feature means by the tokens/contexts that fire it.

The sparsity/faithfulness frontier is COMPUTED LIVE: we sweep the L1 penalty,
train a fresh SAE at each value, and measure its real L0 / R^2 / CE-recovered
(reusing the loaded model + activations, and the already-trained operating-point
SAE, so the sweep only costs one extra SAE training per L1 value).

Run:  python phase3_sae.py
"""

import os

import matplotlib.pyplot as plt
import torch

from sae import SAE, train_sae
from transformer_acts import collect_activations, get_corpus, load_model

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
EPS = 1e-6


@torch.no_grad()
def ce_loss(model, batch):
    return model(batch, labels=batch).loss.item()


@torch.no_grad()
def ce_with_substitution(model, batch, block, transform):
    """Run model with `block`'s output replaced by transform(hidden_states)."""
    def hook(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        new = transform(hs)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    handle = block.register_forward_hook(hook)
    try:
        loss = model(batch, labels=batch).loss.item()
    finally:
        handle.remove()
    return loss


def top_activating(sae, acts, ids, tok, feature, k=6, ctx=6):
    with torch.no_grad():
        f = sae.encode(acts)[:, feature]
    top = torch.topk(f, k).indices.tolist()
    out = []
    for pos in top:
        lo = max(0, pos - ctx)
        context = tok.decode(ids[lo:pos + 1])
        out.append((f[pos].item(), context.replace("\n", " ")))
    return out


# --------------------------------------------------------------------------
# Shared setup: load the model once, collect activations once, and precompute
# the two CE baselines (clean, mean-ablate) that don't depend on the SAE. The
# returned context is reused by both the operating-point scorecard and the live
# frontier sweep, so the expensive parts (model load, activation collection,
# baseline forward passes) happen exactly once.
# --------------------------------------------------------------------------

def prepare(layer=4, max_tokens=200_000):
    model, tok = load_model()
    d_model = model.config.hidden_size
    print(f"model d_model={d_model}, hooking residual after layer {layer}")

    text = get_corpus()
    acts_raw, ids, id_chunks = collect_activations(
        model, tok, layer=layer, text=text, max_tokens=max_tokens)
    print(f"activations {tuple(acts_raw.shape)}")

    # normalise scale so L1 tuning is stable; keep the scale to undo it later
    scale = acts_raw.norm(dim=-1).mean().item()
    acts = acts_raw / scale
    mean_act = acts_raw.mean(0)                      # for the ablation baseline

    block = model.transformer.h[layer - 1]           # output == hidden_states[layer]
    eval_batch = id_chunks[:32]
    clean = ce_loss(model, eval_batch)
    ablate = ce_with_substitution(model, eval_batch, block,
                                  lambda hs: mean_act.expand_as(hs))

    return dict(model=model, tok=tok, ids=ids, acts=acts, scale=scale,
                d_model=d_model, block=block, eval_batch=eval_batch,
                clean=clean, ablate=ablate, layer=layer)


def train_sae_and_metrics(ctx, dict_size, l1_coeff, sae_steps, verbose=False):
    """Train one SAE at a given L1 and return its metrics (incl. CE-recovered).

    Reuses the precomputed clean/ablate CE baselines in `ctx`, so only the
    reconstruction-substitution forward pass is run per call.
    """
    model, acts, scale = ctx["model"], ctx["acts"], ctx["scale"]

    sae = SAE(d_in=ctx["d_model"], dict_size=dict_size)
    train_sae(sae, acts, l1_coeff=l1_coeff, steps=sae_steps,
              log_every=max(1, sae_steps // 3), verbose=verbose)

    # proxy metrics
    with torch.no_grad():
        f = sae.encode(acts)
        h_hat = sae.decode(f)
        fvu = ((acts - h_hat) ** 2).sum().item() / ((acts - acts.mean(0)) ** 2).sum().item()
        l0 = (f > EPS).float().sum(-1).mean().item()
        fire_rate = (f > EPS).float().mean(0)
        n_alive = int((fire_rate > 1e-4).sum())

    # faithfulness: CE-loss recovered vs the shared clean/ablate baselines
    recon = ce_with_substitution(
        model, ctx["eval_batch"], ctx["block"],
        lambda hs: sae.decode(sae.encode(hs / scale)) * scale)
    recovered = 1 - (recon - ctx["clean"]) / (ctx["ablate"] - ctx["clean"] + 1e-9)

    return dict(sae=sae, fvu=fvu, r2=1 - fvu, l0=l0, n_alive=n_alive,
                fire_rate=fire_rate, recon=recon, recovered=recovered)


# --------------------------------------------------------------------------
# The sparsity/faithfulness frontier, measured LIVE by sweeping the L1 penalty.
# Sparser (higher L1) => cleaner, more monosemantic features but lower
# reconstruction fidelity and CE recovered. The operating point (default L1=0.1,
# L0~13) is genuinely sparse yet still ~92% faithful.
# --------------------------------------------------------------------------

def compute_frontier(ctx, dict_size=1024, l1_grid=(0.02, 0.05, 0.10, 0.20),
                     sae_steps=15_000, reuse=None):
    """Sweep L1, training a fresh SAE at each value. Returns rows of
    (l1, L0, R^2, CE_recovered). `reuse` is an optional (l1, l0, r2, recovered)
    tuple for an already-trained point (the operating point) so it isn't
    retrained."""
    print("\n----- computing phase-3 frontier (live L1 sweep) -----")
    rows = []
    for l1 in l1_grid:
        if reuse is not None and abs(l1 - reuse[0]) < 1e-9:
            row = reuse
        else:
            m = train_sae_and_metrics(ctx, dict_size, l1, sae_steps)
            row = (l1, m["l0"], m["r2"], m["recovered"])
        rows.append(row)
        print(f"  L1={row[0]:6.3f}  L0={row[1]:6.2f}  R^2={row[2]:.3f}  "
              f"CE_recovered={row[3]:.3f}")
    return rows


def plot_frontier(rows, chosen=0.10):
    l1s = [p[0] for p in rows]
    l0s = [p[1] for p in rows]
    ce = [p[3] * 100 for p in rows]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(l0s, ce, "o-", color="steelblue")
    for l1, l0, c in zip(l1s, l0s, ce):
        ax.annotate(f"L1={l1:g}", (l0, c), fontsize=8,
                    xytext=(5, -10), textcoords="offset points")
    if chosen in l1s:
        ci = l1s.index(chosen)
        ax.scatter([l0s[ci]], [ce[ci]], s=320, facecolor="none",
                   edgecolor="crimson", lw=2,
                   label=f"operating point (L1={chosen})")
        ax.legend()
    ax.set_xlabel("sparsity  L0  (avg # active features / token)")
    ax.set_ylabel("CE loss recovered  (%)")
    ax.set_title("Phase 3 frontier: sparser features cost faithfulness")
    _save_named(fig, "phase3_frontier.png")


def _save_named(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


def main(layer=4, dict_size=1024, l1_coeff=0.10, sae_steps=15_000,
         max_tokens=200_000, run_frontier=True,
         frontier_l1_grid=(0.02, 0.05, 0.10, 0.20)):
    ctx = prepare(layer=layer, max_tokens=max_tokens)

    # --- operating point: train the SAE and score it ---
    m = train_sae_and_metrics(ctx, dict_size, l1_coeff, sae_steps, verbose=True)
    sae, fire_rate = m["sae"], m["fire_rate"]

    print("\n===== phase 3 SAE scorecard (TinyStories-1M, "
          f"layer {layer}) =====")
    print(f"  reconstruction R^2   : {m['r2']:.4f}   (FVU {m['fvu']:.4f})")
    print(f"  sparsity L0          : {m['l0']:.2f} active / {dict_size} dict")
    print(f"  alive features       : {m['n_alive']}/{dict_size} "
          f"({m['n_alive'] / dict_size:.0%})")
    print(f"  CE loss  clean       : {ctx['clean']:.4f}")
    print(f"  CE loss  +SAE recon  : {m['recon']:.4f}")
    print(f"  CE loss  mean-ablate : {ctx['ablate']:.4f}")
    print(f"  ==> CE loss recovered: {m['recovered']:.1%}")

    # --- interpret a handful of features (the payoff) ---
    alive_idx = fire_rate.argsort(descending=True)[:12].tolist()
    print("\n----- max-activating tokens for a few live features -----")
    for feat in alive_idx[:8]:
        examples = top_activating(sae, ctx["acts"], ctx["ids"], ctx["tok"], feat, k=5)
        shown = "   |   ".join(f"{c!r}" for _, c in examples)
        print(f"  feature {feat:4d} (fires {fire_rate[feat]:.2%}): {shown}")

    _plot(fire_rate, m["recovered"], ctx["clean"], m["recon"], ctx["ablate"], layer)

    # --- live frontier (reusing the operating-point SAE result) ---
    if run_frontier:
        reuse = (l1_coeff, m["l0"], m["r2"], m["recovered"])
        rows = compute_frontier(ctx, dict_size=dict_size, l1_grid=frontier_l1_grid,
                                sae_steps=sae_steps, reuse=reuse)
        plot_frontier(rows, chosen=l1_coeff)

    return sae


def _plot(fire_rate, recovered, clean, recon, ablate, layer):
    fr = fire_rate.cpu().numpy()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.8))

    alive = fr[fr > 1e-4]
    axL.hist(alive, bins=40, color="steelblue")
    axL.set_xlabel("feature firing rate")
    axL.set_ylabel("# features")
    axL.set_title(f"Feature usage ({len(alive)} alive) -- most features are rare")

    bars = axR.bar(["clean", "+SAE\nrecon", "mean\nablate"],
                   [clean, recon, ablate],
                   color=["seagreen", "steelblue", "crimson"])
    axR.set_ylabel("cross-entropy loss (lower = better)")
    axR.set_title(f"CE loss recovered = {recovered:.0%}")
    axR.bar_label(bars, fmt="%.3f")

    fig.suptitle(f"SAE on TinyStories-1M residual stream (layer {layer})",
                 fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "phase3_sae.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
