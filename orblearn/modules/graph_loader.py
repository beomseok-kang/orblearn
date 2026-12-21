"""
Orbital graph construction: quantum chemical matrices (QCMs) -> e3nn node and
edge inputs shared by every backbone.

Matrices come in the qcore AO order produced by orblearn.features.xtb
(per atom: H = [1s, 2s]; C, N, O, F = [2s, 2px, 2pz, 2py]).

Nodes: OrbNet-Equi's diagonal reduction. Each diagonal block X_AA is projected
on auxiliary Gaussians with tabulated 3-index overlaps (overlap3idx.pt), giving
16x0e + 8x1o + 4x2e per matrix. Edges: off-diagonal blocks X_AB scattered into
a padded per-atom layout 2x0e + 1x1o, i.e. a (5, 5) block per matrix.

Both are converted to e3nn's real spherical harmonics basis; the conversion
matrices were found by rotating molecules and matching e3nn's Wigner D
(see test/test_graph_loader.py).
"""
from pathlib import Path

import numpy as np
import torch
from e3nn import o3

OVERLAP_3IDX = Path(__file__).parent / "../constants/overlap3idx.pt"
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}

NODE_IRREPS_PER_MATRIX = o3.Irreps("16x0e + 8x1o + 4x2e")
EDGE_SLOT_IRREPS = o3.Irreps("2x0e + 1x1o")
EDGE_SLOTS = 5
# AO index -> padded slot. Heavy-atom p functions are stored (x, z, y); e3nn's 1o basis is (x, y, z).
AO_TO_SLOT = {1: [0, 1], 6: [0, 2, 4, 3], 7: [0, 2, 4, 3], 8: [0, 2, 4, 3], 9: [0, 2, 4, 3]}

P_TO_E3NN = [0, 2, 1]
_c = np.sqrt(3) / 2
# Auxiliary d basis = D2_TO_AUX @ e3nn 2e basis (sign of the whole block is a free convention).
D2_TO_AUX = torch.tensor(
    [
        [0, 0, -_c, 0, -0.5],
        [1, 0, 0, 0, 0],
        [0, 0, -0.5, 0, _c],
        [0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0],
    ],
    dtype=torch.float64,
)


def node_irreps(n_matrices):
    return (NODE_IRREPS_PER_MATRIX * n_matrices).sort().irreps.simplify()


def edge_irreps_1d(n_matrices):
    """Irreps of an edge block once (2x0e+1x1o) x (2x0e+1x1o) is reduced, see EdgeBlockToIrreps."""
    return (o3.Irreps("5x0e + 4x1o + 1x1e + 1x2e") * n_matrices).sort().irreps.simplify()


class OrbitalGraphBuilder:
    def __init__(self, edge_log_cutoff=12.0):
        raw = torch.load(OVERLAP_3IDX, weights_only=False)
        self.reduction = {z: raw[s] for z, s in SYMBOLS.items()}  # (60, nao_z, nao_z)
        self.edge_log_cutoff = edge_log_cutoff

    def diagonal_reduction(self, z, ao_start, mats):
        """mats: (n_mat, nao, nao) -> (n_atoms, node_irreps(n_mat).dim) in e3nn layout."""
        out = torch.zeros(len(z), mats.shape[0], 60, dtype=torch.float64)
        for atom, (zz, start) in enumerate(zip(z.tolist(), ao_start.tolist())):
            q = self.reduction[zz]
            n = q.shape[-1]
            out[atom] = torch.einsum("cuv,muv->mc", q, mats[:, start : start + n, start : start + n])
        s = out[..., :16]
        p = out[..., 16:40].reshape(*out.shape[:2], 8, 3)[..., P_TO_E3NN]
        d = out[..., 40:60].reshape(*out.shape[:2], 4, 5) @ D2_TO_AUX
        # Group by irrep across matrices: [all 0e | all 1o | all 2e]; channels ordered
        # (auxiliary function, matrix) as in OrbitAll, components m innermost.
        s = s.transpose(1, 2)
        p = p.transpose(1, 2)
        d = d.transpose(1, 2)
        return torch.cat([s.flatten(1), p.flatten(1), d.flatten(1)], dim=1)

    def padded_blocks(self, z, ao_start, mats):
        """(n_mat, nao, nao) -> (n_atoms, n_atoms, n_mat, 5, 5) in the padded e3nn slot layout."""
        n_atoms, n_mat = len(z), mats.shape[0]
        slot = torch.cat([torch.tensor(AO_TO_SLOT[zz]) + EDGE_SLOTS * a for a, zz in enumerate(z.tolist())])
        padded = torch.zeros(n_mat, n_atoms * EDGE_SLOTS, n_atoms * EDGE_SLOTS, dtype=mats.dtype)
        padded[:, slot.unsqueeze(1), slot.unsqueeze(0)] = mats
        return padded.view(n_mat, n_atoms, EDGE_SLOTS, n_atoms, EDGE_SLOTS).permute(1, 3, 0, 2, 4)

    def __call__(self, z, mats):
        """
        z: (n_atoms,) atomic numbers; mats: (n_mat, nao, nao) QCMs in qcore AO order.
        Returns node features, edge_index (2, n_edges) and edge blocks (n_edges, n_mat, 5, 5).
        Edges are all ordered pairs A != B with -log ||X_AB|| < edge_log_cutoff for any matrix,
        as in OrbitAll's GraphLoader.
        """
        z = torch.as_tensor(z)
        mats = torch.as_tensor(mats, dtype=torch.float64)
        nao = torch.tensor([len(AO_TO_SLOT[zz]) for zz in z.tolist()])
        ao_start = torch.cumsum(nao, 0) - nao

        nodes = self.diagonal_reduction(z, ao_start, mats)
        blocks = self.padded_blocks(z, ao_start, mats)
        log_norm = -torch.log(blocks.pow(2).sum((-1, -2)).sqrt() + 1e-6)  # (n_atoms, n_atoms, n_mat)
        mask = (log_norm < self.edge_log_cutoff).any(-1)
        mask.fill_diagonal_(False)
        edge_index = mask.nonzero().t()
        return nodes, edge_index, blocks[edge_index[0], edge_index[1]]


class EdgeBlockToIrreps(torch.nn.Module):
    """
    Reduce padded (5, 5) edge blocks to 1D irreps for backbones that take edge
    features as a single irreps vector: s-s -> 4x0e, s-p and p-s -> 4x1o,
    p-p -> 0e + 1e + 2e (via Wigner 3j), per matrix.
    """

    def __init__(self, n_matrices):
        super().__init__()
        self.n_matrices = n_matrices
        basis = torch.zeros(25, 25)  # rows: output components, cols: flattened (5, 5) block
        row = 0
        for a in range(2):
            for b in range(2):
                basis[row, a * 5 + b] = 1
                row += 1
        for a in range(2):
            for i, j in [(a, 2 + m) for m in range(3)] + [(2 + m, a) for m in range(3)]:  # s_a x p, p x s_a
                basis[row, i * 5 + j] = 1
                row += 1
        pp_cols = [(2 + i) * 5 + (2 + j) for i in range(3) for j in range(3)]
        for l in range(3):
            w = o3.wigner_3j(1, 1, l) * np.sqrt(2 * l + 1)  # (3, 3, 2l+1), orthonormal projection
            for m in range(2 * l + 1):
                basis[row, pp_cols] = w[..., m].flatten()
                row += 1
        # Rows are currently ordered 4x0e, 4x1o, 0e, 1e, 2e; reorder to 5x0e + 4x1o + 1x1e + 1x2e.
        order = list(range(4)) + [16] + list(range(4, 16)) + list(range(17, 25))
        self.register_buffer("basis", basis[order])
        self.irreps_out = edge_irreps_1d(n_matrices)

    def forward(self, blocks):
        """(n_edges, n_mat, 5, 5) -> (n_edges, edge_irreps_1d(n_mat).dim)"""
        per_matrix = blocks.flatten(-2) @ self.basis.t()  # (n_edges, n_mat, 25)
        scalars = per_matrix[..., :5].flatten(1)
        vec_o = per_matrix[..., 5:17].flatten(1)
        vec_e = per_matrix[..., 17:20].flatten(1)
        tensor = per_matrix[..., 20:25].flatten(1)
        return torch.cat([scalars, vec_o, vec_e, tensor], dim=1)
