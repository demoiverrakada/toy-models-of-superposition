"""All hyperparameters for the Toy Models of Superposition reproduction.

Everything is a plain dataclass so experiments can build configs
programmatically (e.g. the sparsity sweep in experiments.py).

Notation follows Elhage et al. (2022), "Toy Models of Superposition":
  n = n_features    number of underlying sparse features in the data
  m = n_hidden      size of the bottleneck the model must squeeze them through
When n > m the model *cannot* give every feature its own orthogonal
direction, so it must choose: ignore features (like PCA) or pack them into
overlapping directions (superposition). Which one it does is governed by
feature sparsity.
"""

from dataclasses import dataclass


@dataclass
class Config:
    # --- data ---
    n_features: int = 5      # n: underlying features (small so we can SEE the geometry)
    n_hidden: int = 2        # m: bottleneck dims (2 => we can plot feature directions directly)

    # feature_prob = probability a given feature is ACTIVE (non-zero) on an example.
    # sparsity = 1 - feature_prob.  Low feature_prob  => high sparsity => superposition.
    # High feature_prob (~1) => dense => PCA-like, no superposition.
    feature_prob: float = 0.05

    # importance[i] = r**i : features decay geometrically in how much the loss
    # cares about reconstructing them. This is what breaks ties about *which*
    # features get represented when there isn't room for all.
    importance_decay: float = 0.9

    # --- training ---
    steps: int = 10_000
    batch_size: int = 1024
    lr: float = 1e-3

    # --- misc ---
    seed: int = 0
    device: str = "cpu"

    @property
    def sparsity(self) -> float:
        return 1.0 - self.feature_prob
