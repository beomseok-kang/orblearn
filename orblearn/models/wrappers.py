import torch.nn as nn

from ..modules.pooling import HEADS


class OrbLearnModel(nn.Module):
    """
    Backbone (per-atom irreps) -> shared readout head -> optional Delta-learning.

    With delta=True the xTB baseline y_base is added to the prediction; for the
    dipole head it is added to the predicted vector before taking the norm, as
    OrbNet-Equi initialises its dipole outputs with the tight-binding dipole.
    """

    def __init__(self, backbone, head="sum", delta=False):
        super().__init__()
        self.backbone = backbone
        self.head_name = head
        self.head = HEADS[head](backbone.irreps_out)
        self.delta = delta

    def forward(self, data):
        out = self.head(self.backbone(data), data)
        if self.delta:
            out = out + data.y_base
        if self.head_name == "dipole":
            out = out.norm(dim=-1, keepdim=True)
        return out


def build_backbone(name, n_matrices, orbital, edge_shells=(2, 1, 0), **kwargs):
    """edge_shells: s, p, d shells per atom in the padded edge blocks (graph_loader.edge_shells(basis))."""
    name = name.lower()
    if tuple(edge_shells) != (2, 1, 0):
        kwargs["edge_shells"] = tuple(edge_shells)
    if name == "unite":
        assert orbital, "UNiTE has no atomic-number input path; it is run with orbital features only"
        from .unite import UNiTE
        return UNiTE(n_matrices=n_matrices, **kwargs)
    if name == "nequip":
        from .nequip import NequIP
        return NequIP(orbital=orbital, n_matrices=n_matrices, **kwargs)
    if name == "equiformer_v3":
        from .equiformer import EquiformerV3
        return EquiformerV3(orbital=orbital, n_matrices=n_matrices, **kwargs)
    if name == "esen":
        from .esen_adapter import ESEN
        return ESEN(orbital=orbital, n_matrices=n_matrices, **kwargs)
    raise ValueError(f"Unknown backbone: {name}")
