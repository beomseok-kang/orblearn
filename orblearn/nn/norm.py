import torch
import torch.nn as nn

from ..interface.e3nn import channel_index
from .functional import channel_norms, invariant


def _invariant_norm(kind, num_channels, momentum):
    if kind == "none":
        return None
    if kind == "batch":
        return nn.BatchNorm1d(num_channels, momentum=momentum, affine=False)
    if kind == "node":
        return nn.LayerNorm(num_channels, elementwise_affine=False)
    raise NotImplementedError(kind)


class EvNorm(nn.Module):
    """
    UNiTE's equivariant normalisation (EvNorm in OrbNet-Equi) on e3nn-layout tensors.

    Returns (invariants, gauge). The invariants are the leading 0e block as is and the norm of
    every other channel, normalised with `norm` ("batch", "node" or "none"). Each channel after
    the leading 0e block has gauge x / (|its norm + beta| + eps), where beta = 1 / (|betainv| + eps)
    is learned per channel; the 0e channels have gauge 1. With norm="none" the plain channel
    norms and x itself are returned.
    """

    def __init__(self, irreps, norm="batch", momentum=0.1, eps=1e-2):
        super().__init__()
        self.irreps = irreps
        self.eps = eps
        mul, ir = irreps[0]
        self.n_invariant = mul if ir == (0, 1) else 0
        self.norm = _invariant_norm(norm, irreps.num_irreps, momentum)
        self.betainv = nn.Parameter(torch.empty(irreps.num_irreps - self.n_invariant).uniform_(0.5, 2.0))
        self.register_buffer("channel_idx", channel_index(irreps), persistent=False)

    def forward(self, x):
        if self.norm is None:
            return channel_norms(x, self.irreps), x
        inv = invariant(x, self.irreps)
        beta = torch.reciprocal(self.betainv.abs() + self.eps)
        scale = torch.cat([torch.ones_like(inv[:, : self.n_invariant]),
                           (inv[:, self.n_invariant :] + beta).abs() + self.eps], dim=1)
        gauge = x / scale[:, self.channel_idx]
        gauge[:, : self.n_invariant] = 1.0  # the 0e block is one component per channel
        return self.norm(inv), gauge
