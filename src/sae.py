"""A minimal sparse autoencoder (SAE), from scratch.

The SAE is trained on the HIDDEN ACTIVATIONS of the toy model, not on the raw
features. For an input x, the toy model's hidden activation is

    h = W x         (a point in the n_hidden-dim bottleneck)

Because features are sparse, h is (almost always) a sparse sum of a few of the
toy model's feature directions (the columns of W). The SAE's job is to *undo*
that superposition: learn a dictionary of directions such that each activation
is explained by a few active, positive coefficients.

Architecture (Anthropic-style, with a pre-encoder bias):

    f     = ReLU( (h - b_dec) W_enc^T + b_enc )     encode -> dict_size features
    h_hat = f W_dec + b_dec                         decode -> reconstruct h

Loss = reconstruction MSE + L1 penalty on f (the sparsity pressure).

The decoder rows W_dec[k] are the learned "dictionary directions". We keep them
unit-norm so the L1 penalty can't be cheated by shrinking f and inflating the
decoder. After training, we compare these directions against the toy model's
TRUE feature directions (columns of W) -- that comparison is the whole point:
the toy setting has known ground truth, so the SAE can actually be graded.
"""

import torch
import torch.nn as nn


class SAE(nn.Module):
    def __init__(self, d_in: int, dict_size: int, seed: int = 0):
        super().__init__()
        self.d_in = d_in
        self.dict_size = dict_size
        torch.manual_seed(seed)

        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(dict_size, d_in))
        self.b_enc = nn.Parameter(torch.zeros(dict_size))
        self.W_dec = nn.Parameter(torch.empty(dict_size, d_in))
        nn.init.xavier_normal_(self.W_enc)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return torch.relu((h - self.b_dec) @ self.W_enc.T + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, h: torch.Tensor):
        f = self.encode(h)
        return self.decode(f), f


def train_sae(sae: SAE, activations: torch.Tensor, l1_coeff: float,
              steps: int = 20_000, batch_size: int = 4096, lr: float = 1e-3,
              seed: int = 0, log_every: int = 5000, verbose: bool = True):
    """Train the SAE on a fixed pool of activations [N, d_in]."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    N = activations.shape[0]

    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=gen)
        h = activations[idx]
        h_hat, f = sae(h)

        recon = ((h - h_hat) ** 2).sum(dim=-1).mean()
        l1 = f.abs().sum(dim=-1).mean()
        loss = recon + l1_coeff * l1

        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()  # keep dictionary directions unit-norm

        if verbose and (step % log_every == 0 or step == steps - 1):
            frac_alive = (f > 1e-6).float().mean(0).gt(0).float().mean().item()
            l0 = (f > 1e-6).float().sum(-1).mean().item()  # avg # active feats
            print(f"step {step:6d}  recon {recon.item():.5f}  "
                  f"L1 {l1.item():.3f}  L0 {l0:.2f}  alive {frac_alive:.2f}")

    return sae
