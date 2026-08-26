"""Training loop for the toy model.

Loss is the IMPORTANCE-WEIGHTED reconstruction error:

    L = mean over batch of  sum_i  importance[i] * (x_i - x_hat_i)^2

The importance weighting is what forces a *choice* under a tight bottleneck:
when the model can't represent every feature well, it spends its limited
capacity on the high-importance ones first.
"""

import torch

from config import Config
from data import generate_batch, importance_weights
from model import ToyModel


def train(cfg: Config, log_every: int = 1000, verbose: bool = True) -> ToyModel:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed)

    model = ToyModel(cfg)
    importance = importance_weights(cfg)  # [n_features]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for step in range(cfg.steps):
        x = generate_batch(cfg, gen)         # [batch, n_features]
        x_hat = model(x)
        err = (x - x_hat) ** 2               # [batch, n_features]
        loss = (importance * err).sum(dim=-1).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if verbose and (step % log_every == 0 or step == cfg.steps - 1):
            print(f"step {step:6d}  loss {loss.item():.6f}")

    return model


if __name__ == "__main__":
    cfg = Config()
    print(f"n_features={cfg.n_features} n_hidden={cfg.n_hidden} "
          f"feature_prob={cfg.feature_prob} (sparsity={cfg.sparsity:.2f})")
    model = train(cfg)
    print("\nGram matrix W^T W (diag=feature norms^2, off-diag=interference):")
    torch.set_printoptions(precision=3, sci_mode=False)
    print(model.gram())
