"""The toy model from Elhage et al. (2022).

It is a linear autoencoder with a single tied weight matrix W and a ReLU:

        h = W x                 down-project  n_features -> n_hidden   (the bottleneck)
        x_hat = ReLU(W^T h + b) up-project    n_hidden  -> n_features

W has shape [n_hidden, n_features]. Column i of W is the direction in the
n_hidden-dimensional bottleneck that feature i is stored along. Everything we
care about lives in W:

  - The GEOMETRY: plotting W's columns (as 2D points when n_hidden=2) shows the
    pentagons / antipodal pairs / etc.
  - The INTERFERENCE between features i and j is their dot product W[:,i]·W[:,j]
    -- captured by the Gram matrix W^T W. Off-diagonal = 0 means orthogonal
    (no superposition); non-zero off-diagonal means the features overlap.
  - A feature is "represented" if ||W[:,i]|| is appreciably > 0; the model
    "drops" a feature by shrinking its column to ~0.

Note the weights are TIED (same W encodes and decodes). This is the classic
setup and is what makes the columns-of-W interpretation clean.
"""

import torch
import torch.nn as nn

from config import Config


class ToyModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        # W: [n_hidden, n_features]. Small random init.
        self.W = nn.Parameter(
            torch.empty(cfg.n_hidden, cfg.n_features, device=cfg.device)
        )
        nn.init.xavier_normal_(self.W)
        # output bias, one per feature
        self.b = nn.Parameter(torch.zeros(cfg.n_features, device=cfg.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_features]
        h = x @ self.W.T          # [batch, n_hidden]   down-project
        out = h @ self.W          # [batch, n_features] up-project (tied W)
        return torch.relu(out + self.b)

    @torch.no_grad()
    def gram(self) -> torch.Tensor:
        """W^T W : [n_features, n_features]. Diagonal = squared feature norms
        (how strongly each feature is represented); off-diagonal = interference."""
        return self.W.T @ self.W
