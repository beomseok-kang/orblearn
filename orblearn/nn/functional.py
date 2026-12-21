import torch

from ..interface.e3nn import channel_index


def channel_norms(x, irreps, eps=1e-4):
    """Stabilised L2 norm sqrt(|x_n|^2 + eps^2) - eps of every channel, scalars included."""
    idx = channel_index(irreps).to(x.device)
    sum_sqr = x.new_zeros(*x.shape[:-1], irreps.num_irreps).index_add_(-1, idx, x.pow(2))
    return (sum_sqr + eps**2).sqrt() - eps


def invariant(x, irreps, eps=1e-4):
    """
    Invariant content of x: a leading 0e block is kept as is, every other channel is
    replaced by its stabilised norm.
    """
    mul, ir = irreps[0]
    if ir != (0, 1):
        return channel_norms(x, irreps, eps)
    rest = irreps[1:]
    return torch.cat([x[..., :mul], channel_norms(x[..., mul:], rest, eps)], dim=-1)


def scalar_mul(x, scalars, irreps):
    """Multiply every component by the scalar of its channel."""
    return x * scalars[..., channel_index(irreps).to(x.device)]
