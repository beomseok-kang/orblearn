import math

import torch
import torch.nn as nn


class IELin(nn.Module):
    """
    Irrep-wise equivariant linear layer of OrbNet-Equi on e3nn-layout tensors:
    one weight matrix per irrep type, shared over m, no bias. Irrep types missing
    from the input give zeros; types missing from the output are dropped.
    """

    def __init__(self, irreps_in, irreps_out):
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        in_slices = {ir: (sl, mul) for (mul, ir), sl in zip(irreps_in, irreps_in.slices())}
        assert len(in_slices) == len(irreps_in), "irreps_in must not repeat an irrep type"
        self.paths = []
        self.weights = nn.ParameterList()
        for mul_out, ir in irreps_out:
            if ir not in in_slices:
                self.paths.append(None)
                continue
            sl, mul_in = in_slices[ir]
            bound = 1 / math.sqrt(mul_in)
            self.weights.append(nn.Parameter(torch.empty(mul_in, mul_out).uniform_(-bound, bound)))
            self.paths.append((sl, mul_in, len(self.weights) - 1))

    def forward(self, x):
        outs = []
        for (mul_out, ir), path in zip(self.irreps_out, self.paths):
            if path is None:
                outs.append(x.new_zeros(*x.shape[:-1], mul_out * ir.dim))
                continue
            sl, mul_in, w = path
            block = x[..., sl].reshape(*x.shape[:-1], mul_in, ir.dim)
            out = torch.einsum("...im,io->...om", block, self.weights[w])
            outs.append(out.reshape(*x.shape[:-1], mul_out * ir.dim))
        return torch.cat(outs, dim=-1)
