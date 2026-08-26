"""Feature-dimensionality metric from Elhage et al. (2022).

For each feature i (column W_i of W), define its dimensionality:

              ||W_i||^2
    D_i = -----------------------
          sum_j ( W_hat_i . W_j )^2       where  W_hat_i = W_i / ||W_i||

Intuition: D_i is "how much of a dimension feature i gets to itself".
  - D_i = 1   : feature i is orthogonal to every other feature -> it owns a
                full, dedicated dimension (no superposition).
  - D_i < 1   : feature i shares its direction with others -> superposition.
  - D_i ~ 0   : feature i is barely represented / swamped by others.

Two facts make this the right lens on the geometry:

  * The SUM over features, sum_i D_i, tends to ~ n_hidden: the model uses all
    the capacity it has. So superposition is exactly "spend a fixed budget of
    n_hidden dimensions over MORE than n_hidden features".

  * Symmetric arrangements land on characteristic "sticky" fractions:
        1      isolated / dedicated dimension
        1/2    antipodal pair (2 features on one line)
        2/3    triangle (3 features in a plane at 120 degrees)
        2/5    pentagon (5 features sharing 2 dimensions equally)
    i.e. k features symmetrically sharing m dimensions each get D = m/k.
"""

import torch


def feature_dimensionality(W: torch.Tensor) -> torch.Tensor:
    """W: [n_hidden, n_features] -> D: [n_features] of dimensionalities."""
    norms_sq = (W ** 2).sum(dim=0)                 # ||W_i||^2, shape [n]
    norms = norms_sq.sqrt().clamp_min(1e-8)
    W_hat = W / norms                              # unit columns, [n_hidden, n]
    proj = W_hat.T @ W                             # proj[i,j] = W_hat_i . W_j, [n,n]
    denom = (proj ** 2).sum(dim=1).clamp_min(1e-8) # sum_j (...)^2, shape [n]
    return norms_sq / denom
