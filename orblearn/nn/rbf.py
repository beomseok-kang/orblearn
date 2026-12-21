import math

import torch
import torch.nn as nn


class GaussianWavelet(nn.Module):
    """
    Even-tempered Gaussian-type Morlet wavelet basis functions.
    Adopted from OrbNet-Equi.
    """

    def __init__(self, in_features, out_features, eps=0.3, alpha=1.08):
        super(GaussianWavelet, self).__init__()
        self.eps = eps
        self.in_features = in_features
        self.out_features = out_features
        self.freq = self.eps * torch.pow(alpha, torch.arange(self.out_features))
        self.freq = nn.Parameter(
            self.freq.unsqueeze(0).expand(in_features, -1).clone(),
            requires_grad=True,
        )

    def basis_func(self, f):
        """
        f: features in the log scale
        """
        freqs = self.freq.abs()
        phi = torch.exp(-f.pow(2) * freqs) * torch.cos(f * freqs * math.pi)
        return phi

    def forward(self, feat):
        size = (*feat.shape[:-1], self.in_features, self.out_features)
        f = feat.unsqueeze(-1).expand(size)
        rbfs = self.basis_func(f)
        return rbfs.view(*size)
