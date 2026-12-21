import torch
import torch.nn as nn
from e3nn import o3


class KernelBroadcast(nn.Module):
    """
    Multiply scalar features by spherical harmonics, as in UNiTE's message passing:
    for each l, `counts[l]` channels f_n give f_n * Y_lm, in e3nn layout with
    parity (-1)^l.
    """

    def __init__(self, counts):
        super().__init__()
        self.counts = [int(c) for c in counts]
        self.irreps_out = o3.Irreps([(c, (l, (-1) ** l)) for l, c in enumerate(self.counts) if c > 0])
        feat_idx, sh_idx = [], []
        feat_head = 0
        for l, c in enumerate(self.counts):
            for n in range(c):
                feat_idx += [feat_head + n] * (2 * l + 1)
                sh_idx += [l * l + m for m in range(2 * l + 1)]
            feat_head += c
        self.register_buffer("feat_idx", torch.tensor(feat_idx), persistent=False)
        self.register_buffer("sh_idx", torch.tensor(sh_idx), persistent=False)

    def forward(self, sh, feat):
        """sh: (..., (lmax+1)^2) e3nn spherical harmonics; feat: (..., sum(counts))"""
        return feat[..., self.feat_idx] * sh[..., self.sh_idx]
