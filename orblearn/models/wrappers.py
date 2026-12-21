import torch.nn as nn

from ..modules.pooling import HEADS


class OrbLearnModel(nn.Module):
    """
    Backbone (per-atom irreps) -> shared readout head -> optional Delta-learning.

    With delta=True the xTB baseline y_base is added to the prediction; for the
    dipole head it is added to the predicted vector before taking the norm, as
    OrbNet-Equi initialises its dipole outputs with the tight-binding dipole.
    """

    def __init__(self, backbone, head="sum", delta=False, charge_offset=False):
        super().__init__()
        self.backbone = backbone
        self.head_name = head
        head_kwargs = {"charge_offset": True} if charge_offset else {}
        self.head = HEADS[head](backbone.irreps_out, **head_kwargs)
        self.delta = delta

    def forward(self, data):
        out = self.head(self.backbone(data), data)
        if self.delta:
            out = out + data.y_base
        if self.head_name == "dipole":
            out = out.norm(dim=-1, keepdim=True)
        return out


def build_backbone(name, n_matrices, orbital, **kwargs):
    name = name.lower()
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
