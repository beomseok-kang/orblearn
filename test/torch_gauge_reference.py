"""
Helpers to run OrbitAll's torch-gauge UNiTE as a numerical reference.
Needs torch-gauge and the OrbitAll code on PYTHONPATH (see test_unite_faithful.py).
"""
import torch
from e3nn import o3

from orblearn.interface.e3nn import metadata_to_irreps


def tg_to_e3nn_basis(lmax):
    """Q[l] with e3nn = Q[l] @ tg for one l-block, from fitting torch-gauge's RSH to e3nn's."""
    from torch_gauge.o3.rsh import RSHxyz
    gen = torch.Generator().manual_seed(0)
    v = torch.nn.functional.normalize(torch.randn(400, 3, generator=gen, dtype=torch.float64), dim=-1)
    tg = RSHxyz(lmax)(v).ten
    Q = []
    for l in range(lmax + 1):
        e = o3.spherical_harmonics(l, v, normalize=True, normalization="norm")
        Q.append(torch.linalg.lstsq(tg[:, l * l:(l + 1) ** 2], e).solution.T)  # e = Q tg
    return Q


def tg_to_e3nn(ten, metadata, Q):
    """torch-gauge 1D layout (per (l,p) block: m-major) -> e3nn layout and basis."""
    out, head = [], 0
    for lp, mul in enumerate(list(metadata)):
        mul, l = int(mul), lp // 2
        if mul == 0:
            continue
        block = ten[..., head:head + mul * (2 * l + 1)].reshape(*ten.shape[:-1], 2 * l + 1, mul)
        block = (Q[l].to(ten.dtype) @ block).transpose(-1, -2)  # (mul, 2l+1)
        out.append(block.reshape(*ten.shape[:-1], -1))
        head += mul * (2 * l + 1)
    return torch.cat(out, dim=-1)
