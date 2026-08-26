"""Synthetic sparse-feature data generator.

Each example is a vector in [0, 1]^n_features where each feature is:
  - zero with probability   (1 - feature_prob)   [the sparsity]
  - otherwise a value drawn uniformly from [0, 1]

Features are independent. This is deliberately the simplest possible data
that exhibits superposition: the ONLY interesting property is sparsity.
There is no hidden correlation structure to discover -- the whole point is
to isolate the effect of sparsity on how the model stores features.
"""

import torch

from config import Config


def generate_batch(cfg: Config, generator: torch.Generator) -> torch.Tensor:
    """Return a [batch_size, n_features] tensor of sparse feature vectors."""
    shape = (cfg.batch_size, cfg.n_features)

    # magnitudes ~ Uniform[0, 1]
    values = torch.rand(shape, generator=generator, device=cfg.device)

    # active mask: 1 with prob feature_prob, else 0
    active = (
        torch.rand(shape, generator=generator, device=cfg.device) < cfg.feature_prob
    ).float()

    return values * active


def importance_weights(cfg: Config) -> torch.Tensor:
    """importance[i] = importance_decay ** i, shape [n_features].

    Used to weight the reconstruction loss so the model prioritises the
    early (high-importance) features when it can't fit them all.
    """
    idx = torch.arange(cfg.n_features, device=cfg.device)
    return cfg.importance_decay ** idx
