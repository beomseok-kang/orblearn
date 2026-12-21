"""
Per-matrix scaling of the orbital inputs, with statistics from training molecules only.

Matrices from different methods (or different terms of one Fock matrix) differ in magnitude
by orders, so without scaling the first mixing layers weight them very unequally.
- Nodes (diagonal reduction): every (matrix, l, auxiliary function) channel is scaled on its
  own. l = 0: subtract the mean and divide by the std over training atoms. l > 0: divide by
  the RMS norm only, so the features stay equivariant. No per-element statistics: in OML the
  node features carry the element identity.
- Edges: each matrix's off-diagonal blocks are divided by one scalar, the RMS Frobenius norm
  of its blocks over training edges. The orbital graph itself is chosen before scaling.
"""
import torch

from .graph_loader import NODE_IRREPS_PER_MATRIX

N_AUX = {l: mul for mul, (l, _) in NODE_IRREPS_PER_MATRIX}  # 16 s, 8 p, 4 d


class InputNormalizer:
    def __init__(self, node_shift, node_scale, edge_scale):
        self.node_shift = node_shift  # (node_dim,), zero outside l = 0
        self.node_scale = node_scale  # (node_dim,)
        self.edge_scale = edge_scale  # (n_mat,)

    @classmethod
    def fit(cls, items, n_matrices):
        """items: iterable of unscaled Data from QM9Orbital (node_orb, edge_orb)."""
        layout = _layout(n_matrices)
        n_ch = {l: N_AUX[l] * n_matrices for l in N_AUX}
        s_sum = torch.zeros(n_ch[0], dtype=torch.float64)
        s_sq = torch.zeros(n_ch[0], dtype=torch.float64)
        norm_sq = {l: torch.zeros(n_ch[l], dtype=torch.float64) for l in (1, 2)}
        edge_sq = torch.zeros(n_matrices, dtype=torch.float64)
        n_atoms = n_edges = 0
        for data in items:
            node = data.node_orb.double()
            s = node[:, layout[0]]
            s_sum += s.sum(0)
            s_sq += s.pow(2).sum(0)
            for l in (1, 2):
                norm_sq[l] += node[:, layout[l]].reshape(len(node), n_ch[l], 2 * l + 1).pow(2).sum((0, 2))
            edge_sq += data.edge_orb.double().pow(2).sum((0, 2, 3))
            n_atoms += len(node)
            n_edges += data.edge_orb.shape[0]
        mean = s_sum / n_atoms
        std = (s_sq / n_atoms - mean.pow(2)).clamp_min(0).sqrt()
        shift = torch.zeros(layout["dim"], dtype=torch.float64)
        scale = torch.ones(layout["dim"], dtype=torch.float64)
        shift[layout[0]] = mean
        scale[layout[0]] = std
        for l in (1, 2):
            rms = (norm_sq[l] / n_atoms).sqrt()
            scale[layout[l]] = rms.repeat_interleave(2 * l + 1)
        edge_scale = (edge_sq / n_edges).sqrt()
        return cls(shift, _guard(scale), _guard(edge_scale))

    def __call__(self, data):
        data.node_orb = ((data.node_orb.double() - self.node_shift) / self.node_scale).to(data.node_orb.dtype)
        data.edge_orb = (data.edge_orb.double() / self.edge_scale[:, None, None]).to(data.edge_orb.dtype)
        return data

    def state_dict(self):
        return {"node_shift": self.node_shift, "node_scale": self.node_scale, "edge_scale": self.edge_scale}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["node_shift"], state["node_scale"], state["edge_scale"])


def _guard(scale, rel_tol=1e-8):
    # Channels that are zero in the training data up to round-off (e.g. the l = 2 features of S,
    # whose on-atom block is the identity in an s/p basis, come out at ~1e-19) are left unscaled;
    # dividing by their round-off scale would turn noise into O(1), non-equivariant inputs.
    return torch.where(scale > rel_tol * scale.max(), scale, torch.ones_like(scale))


def _layout(n_matrices):
    """Index ranges of the l = 0, 1, 2 parts of node_irreps(n_matrices); channels are (aux, matrix)."""
    sizes = {l: N_AUX[l] * n_matrices * (2 * l + 1) for l in N_AUX}
    start1, start2 = sizes[0], sizes[0] + sizes[1]
    return {
        0: torch.arange(0, start1),
        1: torch.arange(start1, start2),
        2: torch.arange(start2, start2 + sizes[2]),
        "dim": start2 + sizes[2],
    }
