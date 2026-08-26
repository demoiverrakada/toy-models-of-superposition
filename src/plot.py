"""Visualisations for the toy model (n_hidden == 2).

Two views, both derived entirely from W:

  plot_feature_geometry  -- each feature is column i of W, drawn as an arrow
                            from the origin in the 2D bottleneck. Superposition
                            shows up as MORE arrows than dimensions, spaced out
                            into regular shapes (antipodal pair, triangle,
                            pentagon, ...). Dropped features have ~zero length.

  plot_gram              -- heatmap of W^T W. Bright diagonal = represented
                            features; bright off-diagonal = interference between
                            features sharing overlapping directions.
"""

import matplotlib.pyplot as plt
import numpy as np

from model import ToyModel


def plot_feature_geometry(model: ToyModel, ax, title: str = "") -> None:
    W = model.W.detach().cpu().numpy()  # [2, n_features]
    n = W.shape[1]
    colors = plt.cm.viridis(np.linspace(0, 1, n))

    lim = max(1.0, float(np.abs(W).max()) * 1.15)
    for i in range(n):
        ax.arrow(0, 0, W[0, i], W[1, i],
                 head_width=0.03 * lim, length_includes_head=True,
                 color=colors[i], alpha=0.9)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ls=":", color="gray", alpha=0.5))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.axhline(0, color="k", lw=0.3); ax.axvline(0, color="k", lw=0.3)


def plot_gram(model: ToyModel, ax, title: str = "") -> None:
    g = model.gram().detach().cpu().numpy()
    im = ax.imshow(g, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(title, fontsize=10)
    return im
