"""
Channel-wise Clebsch-Gordan coupling of two O(3) feature tensors in e3nn layout: the on-site
tensor product of UNiTE (OrbNet-Equi, Qiao et al.).
"""
import math
from itertools import product

import torch
import torch.nn as nn
from e3nn import o3

from ..interface.e3nn import metadata_to_irreps


def _slot_irrep(slot):
    """Irrep of metadata slot `slot` (slots alternate polar, pseudo for l = 0, 1, ...)."""
    l, pseudo = divmod(slot, 2)
    return o3.Irrep(l, (-1) ** (l + pseudo))


def _irrep_slot(ir):
    return 2 * ir.l + int(ir.p != (-1) ** ir.l)


def _block_starts(metadata):
    sizes = torch.tensor([int(mul) * (2 * (slot // 2) + 1) for slot, mul in enumerate(metadata)])
    return (torch.cumsum(sizes, 0) - sizes).tolist()


def coupling_paths(metadata_1, metadata_2, trunc_in=True):
    """
    The coupling paths as (output slot, slot 1, slot 2, number of channels), in output order.

    Every pair of input blocks couples into each irrep of their product (triangle rule and
    parity, from e3nn) up to the largest l of the metadata. A path pairs channel n of x1 with
    channel n of x2 for the first min(n1, n2, cap) channels. cap is the larger input
    multiplicity of the output type, or with trunc_in of the type (l1 + l2, output parity
    class), and trunc_in also drops pairs with l1 + l2 above the largest l. Inside an output
    block the paths are stacked by (l1, l2, pseudo1, pseudo2), which is the channel order the
    trained UNiTE weights expect.
    """
    lmax = len(metadata_1) // 2 - 1
    widest = [max(int(a), int(b)) for a, b in zip(metadata_1, metadata_2)]
    per_output = {}
    for slot1, slot2 in product(range(len(metadata_1)), repeat=2):
        ir1, ir2 = _slot_irrep(slot1), _slot_irrep(slot2)
        if trunc_in and ir1.l + ir2.l > lmax:
            continue
        for ir_out in ir1 * ir2:
            if ir_out.l > lmax:
                continue
            slot_out = _irrep_slot(ir_out)
            cap_slot = 2 * (ir1.l + ir2.l) + slot_out % 2 if trunc_in else slot_out
            channels = min(int(metadata_1[slot1]), int(metadata_2[slot2]), widest[cap_slot])
            if channels > 0:
                order = (ir1.l, ir2.l, slot1 % 2, slot2 % 2)
                per_output.setdefault(slot_out, []).append((order, slot1, slot2, channels))
    return [(slot_out, slot1, slot2, channels)
            for slot_out in sorted(per_output)
            for _, slot1, slot2, channels in sorted(per_output[slot_out])]


class CGPCoupler(nn.Module):
    """
    Couples x1 and x2 channel by channel with Clebsch-Gordan coefficients along every path of
    `coupling_paths`. Inputs and output are e3nn-layout tensors whose irreps come from O(3)
    metadata (see metadata_to_irreps). Coefficients are e3nn's Wigner 3j symbols times
    sqrt(2l + 1), i.e. unitary Clebsch-Gordan normalisation in e3nn's real basis.
    """

    def __init__(self, metadata_1, metadata_2, trunc_in=True):
        super().__init__()
        assert len(metadata_1) == len(metadata_2) and len(metadata_1) % 2 == 0
        paths = coupling_paths(metadata_1, metadata_2, trunc_in)
        metadata_out = [0] * len(metadata_1)
        for slot_out, _, _, channels in paths:
            metadata_out[slot_out] += channels

        starts1, starts2 = _block_starts(metadata_1), _block_starts(metadata_2)
        starts_out = _block_starts(metadata_out)
        filled = [0] * len(metadata_out)
        gather1, gather2, scatter, coeffs = [], [], [], []
        for slot_out, slot1, slot2, channels in paths:
            l1, l2, l = slot1 // 2, slot2 // 2, slot_out // 2
            w3j = o3.wigner_3j(l1, l2, l, dtype=torch.float64) * math.sqrt(2 * l + 1)
            m1, m2, m = torch.nonzero(w3j.abs() > 1e-12, as_tuple=True)
            channel = torch.arange(channels).unsqueeze(1)
            gather1.append((starts1[slot1] + channel * (2 * l1 + 1) + m1).flatten())
            gather2.append((starts2[slot2] + channel * (2 * l2 + 1) + m2).flatten())
            scatter.append((starts_out[slot_out] + (filled[slot_out] + channel) * (2 * l + 1) + m).flatten())
            coeffs.append(w3j[m1, m2, m].repeat(channels))
            filled[slot_out] += channels

        self.register_buffer("idx1", torch.cat(gather1), persistent=False)
        self.register_buffer("idx2", torch.cat(gather2), persistent=False)
        self.register_buffer("idx_out", torch.cat(scatter), persistent=False)
        self.register_buffer("coeffs", torch.cat(coeffs), persistent=False)
        self.metadata_out = torch.tensor(metadata_out)
        self.irreps_in1 = metadata_to_irreps(metadata_1)
        self.irreps_in2 = metadata_to_irreps(metadata_2)
        self.irreps_out = metadata_to_irreps(metadata_out)

    def forward(self, x1, x2):
        products = x1[..., self.idx1] * x2[..., self.idx2] * self.coeffs.to(x1.dtype)
        out = x1.new_zeros(*x1.shape[:-1], self.irreps_out.dim)
        return out.index_add_(-1, self.idx_out, products)
