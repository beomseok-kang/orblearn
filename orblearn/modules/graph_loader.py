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
import math
from pathlib import Path

import numpy as np
import torch
from e3nn import o3

CONSTANTS = Path(__file__).parent / "../constants"
OVERLAP_3IDX = CONSTANTS / "overlap3idx.pt"
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}

NODE_IRREPS_PER_MATRIX = o3.Irreps("16x0e + 8x1o + 4x2e")
EDGE_SLOT_IRREPS = o3.Irreps("2x0e + 1x1o")
EDGE_SLOTS = 5
# Number of s, p, d shells per atom in the padded edge layout. Slots are ordered s shells, p shells
# (x, y, z each), d shells (e3nn 2e order each); every shell is one channel of the block invariants.
MINIMAL_SHELLS = (2, 1, 0)
# AO index -> padded slot. Heavy-atom p functions are stored (x, z, y); e3nn's 1o basis is (x, y, z).
AO_TO_SLOT = {1: [0, 1], 6: [0, 2, 4, 3], 7: [0, 2, 4, 3], 8: [0, 2, 4, 3], 9: [0, 2, 4, 3]}
_HEAVY_STO3G = [0, 1, 2, 4, 3]  # 1s, 2s, 2p (x, z, y)
_VALENCE_SP = {1: [0], **{z: [0, 2, 4, 3] for z in (6, 7, 8, 9)}}  # H s; heavy s, p (x, z, y)
# def2-SVP in the layout 3x0e + 2x1o + 1x2e: H 1s 2s 2p; heavy 1s 2s 3s, 2p 3p (x, z, y), 3d (descending m)
_DEF2_SVP = {1: [0, 1, 3, 5, 4], **{z: [0, 1, 2, 3, 5, 4, 6, 8, 7, 9, 10, 11, 12, 13] for z in (6, 7, 8, 9)}}
# basis name -> (3-index overlap file, AO -> slot map[, edge shells]). AOs are in per-shell descending m;
# how the files were made is described in orblearn/constants/README.md.
BASES = {
    "gfn1": (OVERLAP_3IDX, AO_TO_SLOT),  # H 1s as STO-6G; used for all GFN1-xTB models in the paper
    "gfn1_tblite": (CONSTANTS / "overlap3idx_gfn1_tblite.pt", AO_TO_SLOT),  # H 1s STO-4G as tblite builds it
    "pbe_sto-3g": (CONSTANTS / "overlap3idx_pbe_sto-3g.pt", {1: [0], **{z: _HEAVY_STO3G for z in (6, 7, 8, 9)}}),
    "pm6": (CONSTANTS / "overlap3idx_pm6.pt", _VALENCE_SP),  # MOPAC PM6 Slater AOs
    # g-xTB contraction coefficients depend on the molecule: the file holds per-element primitive
    # tensors, contracted per atom with the coefficients stored in the feature file (contract_primitive).
    "gxtb": (CONSTANTS / "overlap3idx_gxtb_primitive.pt", _VALENCE_SP),
    "pbe_def2-svp": (CONSTANTS / "overlap3idx_pbe_def2-svp.pt", _DEF2_SVP, (3, 2, 1)),
}


def edge_shells(basis):
    entry = BASES[basis]
    return entry[2] if len(entry) > 2 else MINIMAL_SHELLS


def slot_irreps(shells):
    return o3.Irreps([(n, (l, (-1) ** l)) for l, n in enumerate(shells) if n])


def slot_channel(shells):
    """Channel (shell) index of every padded slot."""
    channels = []
    for l, n in enumerate(shells):
        for _ in range(n):
            channels += [len(set(channels))] * (2 * l + 1)
    return torch.tensor(channels)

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


def contract_primitive(entry, coeffs):
    """
    (60, nao, nao) of one atom from its element's primitive tensor {"q", "shells"} and the atom's raw
    Molden contraction coefficients (g-xTB writes them for raw Cartesian primitives r^l exp(-a r^2)).
    """
    columns, offset = [], 0
    for l, alphas in entry["shells"]:
        coeffs_l = torch.as_tensor(coeffs[offset : offset + len(alphas)], dtype=torch.float64)
        offset += len(alphas)
        radial_norm = torch.sqrt(2 * (2 * alphas) ** (l + 1.5) / math.gamma(l + 1.5))
        unit = coeffs_l / (radial_norm * math.sqrt((2 * l + 1) / (4 * math.pi)))  # on unit-norm primitives
        overlap = (2 * torch.sqrt(torch.outer(alphas, alphas)) / (alphas[:, None] + alphas[None, :])) ** (l + 1.5)
        unit = unit / torch.sqrt(unit @ overlap @ unit)
        columns.append(torch.kron(unit[:, None], torch.eye(2 * l + 1, dtype=torch.float64)))
    assert offset == len(coeffs), "coefficient count does not match the element's shells"
    contraction = torch.block_diag(*columns)
    return torch.einsum("kpq,pi,qj->kij", entry["q"], contraction, contraction)


def node_irreps(n_matrices):
    return (NODE_IRREPS_PER_MATRIX * n_matrices).sort().irreps.simplify()


def edge_irreps_1d(n_matrices):
    """Irreps of an edge block once (2x0e+1x1o) x (2x0e+1x1o) is reduced, see EdgeBlockToIrreps."""
    return (o3.Irreps("5x0e + 4x1o + 1x1e + 1x2e") * n_matrices).sort().irreps.simplify()


class OrbitalGraphBuilder:
    def __init__(self, edge_log_cutoff=12.0, basis="gfn1"):
        path, self.ao_to_slot = BASES[basis][:2]
        self.shells = edge_shells(basis)
        self.slot_irreps = slot_irreps(self.shells)
        self.n_slots = self.slot_irreps.dim
        # AO d components (descending m, the auxiliary convention) -> e3nn 2e, as for the node d features
        self.slot_rotation = None
        if self.shells[2:] and self.shells[2]:
            self.slot_rotation = torch.eye(self.n_slots, dtype=torch.float64)
            for start in range(self.n_slots - 5 * self.shells[2], self.n_slots, 5):
                self.slot_rotation[start : start + 5, start : start + 5] = D2_TO_AUX.t()
        raw = torch.load(path, weights_only=False)
        # (60, nao_z, nao_z) per element, or {"q", "shells"} primitive entries for per-atom contraction
        self.reduction = {z: raw[s] for z, s in SYMBOLS.items()}
        self.per_atom = isinstance(self.reduction[1], dict)
        self.edge_log_cutoff = edge_log_cutoff

    def atom_reductions(self, z, coeffs):
        """Per-atom (60, nao, nao) from the concatenated per-atom coefficients of one molecule."""
        out, offset = [], 0
        for zz in z.tolist():
            entry = self.reduction[zz]
            n = sum(len(alphas) for _, alphas in entry["shells"])
            out.append(contract_primitive(entry, coeffs[offset : offset + n]))
            offset += n
        assert offset == len(coeffs), "coefficient count does not match the molecule"
        return out

    def diagonal_reduction(self, z, ao_start, mats, reductions=None):
        """mats: (n_mat, nao, nao) -> (n_atoms, node_irreps(n_mat).dim) in e3nn layout."""
        out = torch.zeros(len(z), mats.shape[0], 60, dtype=torch.float64)
        for atom, (zz, start) in enumerate(zip(z.tolist(), ao_start.tolist())):
            q = self.reduction[zz] if reductions is None else reductions[atom]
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
        """(n_mat, nao, nao) -> (n_atoms, n_atoms, n_mat, n_slots, n_slots) in the padded e3nn slot layout."""
        n_atoms, n_mat, n_slots = len(z), mats.shape[0], self.n_slots
        slot = torch.cat([torch.tensor(self.ao_to_slot[zz]) + n_slots * a for a, zz in enumerate(z.tolist())])
        padded = torch.zeros(n_mat, n_atoms * n_slots, n_atoms * n_slots, dtype=mats.dtype)
        padded[:, slot.unsqueeze(1), slot.unsqueeze(0)] = mats
        blocks = padded.view(n_mat, n_atoms, n_slots, n_atoms, n_slots).permute(1, 3, 0, 2, 4)
        if self.slot_rotation is not None:
            rotation = self.slot_rotation.to(mats.dtype)
            blocks = rotation @ blocks @ rotation.t()
        return blocks

    def __call__(self, z, mats, graph_mats=None, coeffs=None):
        """
        z: (n_atoms,) atomic numbers; mats: (n_mat, nao, nao) QCMs in qcore AO order.
        Returns node features, edge_index (2, n_edges) and edge blocks (n_edges, n_mat, n_slots, n_slots).
        Edges are all ordered pairs A != B with -log ||X_AB|| < edge_log_cutoff for any matrix,
        as in OrbitAll's GraphLoader. If graph_mats is given, the edges are chosen from those
        matrices instead, so a subset of features can be used on a fixed graph. coeffs (per-atom
        contraction coefficients, concatenated) is required for bases with per-atom tensors (gxtb).
        """
        z = torch.as_tensor(z)
        mats = torch.as_tensor(mats, dtype=torch.float64)
        nao = torch.tensor([len(self.ao_to_slot[zz]) for zz in z.tolist()])
        ao_start = torch.cumsum(nao, 0) - nao

        if self.per_atom != (coeffs is not None):
            raise ValueError("coeffs must be given exactly for bases with per-atom 3-index tensors")
        reductions = self.atom_reductions(z, coeffs) if self.per_atom else None
        nodes = self.diagonal_reduction(z, ao_start, mats, reductions)
        blocks = self.padded_blocks(z, ao_start, mats)
        graph_blocks = blocks
        if graph_mats is not None:
            graph_blocks = self.padded_blocks(z, ao_start, torch.as_tensor(graph_mats, dtype=torch.float64))
        log_norm = -torch.log(graph_blocks.pow(2).sum((-1, -2)).sqrt() + 1e-6)  # (n_atoms, n_atoms, n_mat)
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
