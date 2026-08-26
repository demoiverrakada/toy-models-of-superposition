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


# The sparsity/faithfulness frontier, measured by sweeping the L1 penalty
# (see the phase-3 L1 sweep). Sparser (higher L1) => cleaner, more monosemantic
# features but lower reconstruction fidelity and CE recovered. We operate at
# L1=0.1 (L0~13): genuinely sparse yet still ~92% faithful.
FRONTIER = [  # (l1, L0, R^2, CE_recovered)
    (0.02, 70.0, 0.983, 0.982),
    (0.05, 27.2, 0.962, 0.956),
    (0.10, 13.0, 0.933, 0.923),
    (0.20, 6.6, 0.877, 0.845),
]


def plot_frontier(chosen=0.10):
    l1s = [p[0] for p in FRONTIER]
    l0s = [p[1] for p in FRONTIER]
    ce = [p[3] * 100 for p in FRONTIER]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(l0s, ce, "o-", color="steelblue")
    for l1, l0, c in zip(l1s, l0s, ce):
        ax.annotate(f"L1={l1}", (l0, c), fontsize=8,
                    xytext=(5, -10), textcoords="offset points")
    ci = l1s.index(chosen)
    ax.scatter([l0s[ci]], [ce[ci]], s=320, facecolor="none",
               edgecolor="crimson", lw=2, label=f"operating point (L1={chosen})")
    ax.set_xlabel("sparsity  L0  (avg # active features / token)")
    ax.set_ylabel("CE loss recovered  (%)")
    ax.set_title("Phase 3 frontier: sparser features cost faithfulness")
    ax.legend()
    _save_named(fig, "phase3_frontier.png")


def _save_named(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


def main(layer=4, dict_size=1024, l1_coeff=0.10, sae_steps=15_000,
         max_tokens=200_000):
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

    # --- train SAE on the (normalised) residual stream ---
    sae = SAE(d_in=d_model, dict_size=dict_size)
    train_sae(sae, acts, l1_coeff=l1_coeff, steps=sae_steps, log_every=sae_steps // 3)

    # --- proxy metrics ---
    with torch.no_grad():
        f = sae.encode(acts)
        h_hat = sae.decode(f)
        fvu = ((acts - h_hat) ** 2).sum().item() / ((acts - acts.mean(0)) ** 2).sum().item()
        l0 = (f > EPS).float().sum(-1).mean().item()
        fire_rate = (f > EPS).float().mean(0)
        n_alive = int((fire_rate > 1e-4).sum())

    # --- CE-loss recovered (faithfulness) ---
    block = model.transformer.h[layer - 1]           # its output == hidden_states[layer]
    eval_batch = id_chunks[:32]
    clean = ce_loss(model, eval_batch)
    recon = ce_with_substitution(model, eval_batch, block,
                                 lambda hs: sae.decode(sae.encode(hs / scale)) * scale)
    ablate = ce_with_substitution(model, eval_batch, block,
                                  lambda hs: mean_act.expand_as(hs))
    recovered = 1 - (recon - clean) / (ablate - clean + 1e-9)

    print("\n===== phase 3 SAE scorecard (TinyStories-1M, "
          f"layer {layer}) =====")
    print(f"  reconstruction R^2   : {1 - fvu:.4f}   (FVU {fvu:.4f})")
    print(f"  sparsity L0          : {l0:.2f} active / {dict_size} dict")
    print(f"  alive features       : {n_alive}/{dict_size} "
          f"({n_alive / dict_size:.0%})")
    print(f"  CE loss  clean       : {clean:.4f}")
    print(f"  CE loss  +SAE recon  : {recon:.4f}")
    print(f"  CE loss  mean-ablate : {ablate:.4f}")
    print(f"  ==> CE loss recovered: {recovered:.1%}")

    # --- interpret a handful of features (the payoff) ---
    alive_idx = fire_rate.argsort(descending=True)[:12].tolist()
    print("\n----- max-activating tokens for a few live features -----")
    for feat in alive_idx[:8]:
        examples = top_activating(sae, acts, ids, tok, feat, k=5)
        shown = "   |   ".join(f"{c!r}" for _, c in examples)
        print(f"  feature {feat:4d} (fires {fire_rate[feat]:.2%}): {shown}")

    _plot(fire_rate, recovered, clean, recon, ablate, layer)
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
    plot_frontier()
    main()
