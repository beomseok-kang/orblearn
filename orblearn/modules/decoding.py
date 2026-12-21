import torch.nn as nn

from ..interface.e3nn import metadata_to_irreps
from ..nn.functional import scalar_mul
from ..nn.linear import IELin
from ..nn.norm import EvNorm
from ..o3.cg_coupler import CGPCoupler
from ..util.functional import resolve_activation


class OrbNetEquiDecoding(nn.Module):
    """UNiTE node-wise decoding block (OrbitAll SelfInteraction1d) on e3nn-layout tensors."""

    def __init__(self, metadata, norm="batch", activation="swish"):
        super().__init__()
        self.irreps = metadata_to_irreps(metadata)
        dim = self.irreps.num_irreps
        self.activation = resolve_activation(activation)
        self.norm1 = EvNorm(self.irreps, norm)
        self.preg = IELin(self.irreps, self.irreps)
        self.pre1 = nn.Linear(dim, dim, bias=True)
        self.pre2 = nn.Linear(dim, dim, bias=True)
        self.onsite_cg = CGPCoupler(metadata, metadata, trunc_in=True)
        self.postg = IELin(self.onsite_cg.irreps_out, self.irreps)
        self.norm2 = EvNorm(self.irreps, norm)
        self.post1 = nn.Linear(dim, dim, bias=True)
        self.post2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        h0, g0 = self.norm1(self.preg(x))
        h1 = self.activation(self.pre2(self.activation(self.pre1(h0))))
        f1 = scalar_mul(g0, h1, self.irreps)

        h2, g2 = self.norm2(self.postg(self.onsite_cg(x, f1)))
        h3 = self.activation(self.post2(self.activation(self.post1(h2))))
        f2 = scalar_mul(g2, h3, self.irreps)
        return x + f1 + f2
