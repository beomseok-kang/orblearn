"""
Readout heads shared by every backbone. They only see the backbone's per-atom
irreps features, so differences between backbones come from the representation.
Follows OrbNet-Equi / OrbitAll readouts (scalar, scalarattentive, vector).
"""
import torch
import torch.nn as nn
from e3nn import o3
from torch_geometric.utils import softmax
from torch_scatter import scatter

from ..nn.functional import invariant
from ..nn.linear import IELin

ANGSTROM_TO_BOHR = 1 / 0.529177


class ElementShift(nn.Module):
    """Per-element bias b_z, set from a linear fit on the training targets."""

    def __init__(self):
        super().__init__()
        self.shift = nn.Embedding(100, 1)
        nn.init.zeros_(self.shift.weight)

    def forward(self, z):
        return self.shift(z).squeeze(-1)

    @torch.no_grad()
    def fit(self, element_counts, targets, elements=(1, 6, 7, 8, 9), intensive=False):
        """Least squares of targets on element counts (fractions if intensive)."""
        x = torch.as_tensor(element_counts, dtype=torch.float64)
        if intensive:
            x = x / x.sum(1, keepdim=True)
        y = torch.as_tensor(targets, dtype=torch.float64).reshape(-1, 1)
        # The default CPU driver (gelsy) returns wrong, run-to-run varying coefficients when an
        # element is absent from the training subset (rank-deficient counts); gelsd does not.
        coef = torch.linalg.lstsq(x, y, driver="gelsd").solution.squeeze(1)
        self.shift.weight[list(elements), 0] = coef.to(self.shift.weight.dtype)
        return (y.squeeze(1) - x @ coef).numpy()


class ChargeShift(nn.Module):
    """Per-total-charge bias b_Q, fitted together with the element biases (OrbitAll's charge shift)."""

    max_charge = 10

    def __init__(self):
        super().__init__()
        self.shift = nn.Embedding(2 * self.max_charge + 1, 1)
        nn.init.zeros_(self.shift.weight)

    def forward(self, charge):
        return self.shift(charge + self.max_charge).squeeze(-1)


class SumHead(nn.Module):
    """Extensive scalar: sum over atoms of W . invariants + b_z, plus b_Q per molecule if charge_offset."""

    def __init__(self, irreps_in, charge_offset=False):
        super().__init__()
        self.irreps_in = irreps_in
        self.out = nn.Linear(irreps_in.num_irreps, 1)
        self.shift = ElementShift()
        self.charge_shift = ChargeShift() if charge_offset else None
        self.register_buffer("scale", torch.ones(()))

    def forward(self, node, data):
        atom = self.scale * self.out(invariant(node, self.irreps_in)).squeeze(-1) + self.shift(data.z)
        out = scatter(atom, data.batch, dim=0, dim_size=data.num_graphs, reduce="sum")
        if self.charge_shift is not None:
            out = out + self.charge_shift(data.charge)
        return out.unsqueeze(-1)


class AttentionHead(nn.Module):
    """Intensive scalar: softmax(W_a . inv)-weighted average of W_o . inv + b_z."""

    def __init__(self, irreps_in):
        super().__init__()
        self.irreps_in = irreps_in
        self.out = nn.Linear(irreps_in.num_irreps, 1)
        self.attn = nn.Linear(irreps_in.num_irreps, 1, bias=False)
        self.shift = ElementShift()
        self.register_buffer("scale", torch.ones(()))

    def forward(self, node, data):
        inv = invariant(node, self.irreps_in)
        atom = self.scale * self.out(inv).squeeze(-1) + self.shift(data.z)
        # OrbitAll divides the attention logits by 16
        weight = softmax(self.attn(inv).squeeze(-1) / 16, data.batch, num_nodes=data.num_nodes)
        return scatter(atom * weight, data.batch, dim=0, dim_size=data.num_graphs, reduce="sum").unsqueeze(-1)


class DipoleHead(nn.Module):
    """
    Dipole vector (e*bohr) from atomic charges, shifted to sum to zero, and atomic
    dipoles: mu = sum_A q_A (R_A - mean R) + mu_A.
    """

    def __init__(self, irreps_in):
        super().__init__()
        self.out = IELin(irreps_in, o3.Irreps("1x0e + 1x1o"))
        self.register_buffer("scale", torch.ones(()))

    def forward(self, node, data):
        out = self.scale * self.out(node)
        charge, atomic_dipole = out[:, 0], out[:, 1:4]
        pos = data.pos * ANGSTROM_TO_BOHR
        center = scatter(pos, data.batch, dim=0, dim_size=data.num_graphs, reduce="mean")
        per_atom = charge.unsqueeze(-1) * (pos - center[data.batch]) + atomic_dipole
        return scatter(per_atom, data.batch, dim=0, dim_size=data.num_graphs, reduce="sum")


HEADS = {"sum": SumHead, "attention": AttentionHead, "dipole": DipoleHead}
