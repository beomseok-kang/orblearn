import torch
from e3nn import o3


def metadata_to_irreps(metadata, group="o3"):
    """
    OrbNet-Equi O(3) metadata -> e3nn Irreps, keeping the metadata's block order (the
    convention of the torch-gauge library used by the OrbitAll code).

    o3 metadata lists [n(l=0, polar), n(l=0, pseudo), n(l=1, polar), ...]; polar means
    parity (-1)^l (like Y_l), pseudo means -(-1)^l. so3 metadata lists n(l) and is
    treated as polar.
    """
    irreps = []
    for i, mul in enumerate(list(metadata)):
        mul = int(mul)
        if group == "o3":
            l, pseudo = i // 2, i % 2
        else:
            l, pseudo = i, 0
        if mul > 0:
            irreps.append((mul, (l, (-1) ** l * (-1 if pseudo else 1))))
    return o3.Irreps(irreps)


def channel_index(irreps):
    """For each component of an e3nn-layout tensor, the index of its channel (multiplicity copy)."""
    idx = []
    head = 0
    for mul, ir in irreps:
        idx += [head + c for c in range(mul) for _ in range(ir.dim)]
        head += mul
    return torch.tensor(idx, dtype=torch.long)


def polar_mask(irreps):
    """True for components with parity (-1)^l."""
    return torch.cat([torch.full((mul * ir.dim,), ir.p == (-1) ** ir.l) for mul, ir in irreps])
