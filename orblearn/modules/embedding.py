from typing import NamedTuple

import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import BatchNorm

from ..modules.graph_loader import node_irreps
from ..nn.linear import IELin
from ..nn.norm import EvNorm
from ..nn.rbf import GaussianWavelet
from ..nn.functional import scalar_mul
from ..util.functional import resolve_activation

# Padded edge-block slots 2x0e + 1x1o grouped into channels: s1, s2, p.
SLOT_CHANNEL = torch.tensor([0, 1, 2, 2, 2])


def block_invariant(blocks, eps=1e-4):
    """(E, 5, 5, n_mat) -> (E, 3, 3, n_mat): norm of every (bra channel, ket channel) sub-block."""
    idx = SLOT_CHANNEL.to(blocks.device)
    sq = blocks.pow(2)
    sq = sq.new_zeros(sq.shape[0], 3, 5, sq.shape[-1]).index_add_(1, idx, sq)
    sq = sq.new_zeros(sq.shape[0], 3, 3, sq.shape[-1]).index_add_(2, idx, sq)
    return (sq + eps**2).sqrt() - eps


class OrbNetEquiEmbedding(nn.Module):
    """
    UNiTE embedding (OrbitAll EmbeddingSO3) on edge lists.

    Nodes: diagonal-reduction irreps -> hidden irreps. Edges: attention RBFs from the
    log-norms of the orbital blocks, block features lifted to `block_dim` channels,
    and spherical harmonics of the A->B unit vectors.
    """

    def __init__(self, irreps_in, irreps_hidden, n_matrices, edge_rbf_dim=16, attn_dim=32, block_dim=8,
                 norm="batch", activation="swish"):
        super().__init__()
        dim = irreps_hidden.num_irreps
        self.irreps_hidden = irreps_hidden
        self.lmax = irreps_hidden.lmax
        self.activation = resolve_activation(activation)
        self.node_lin1 = IELin(irreps_in, irreps_hidden)
        self.norm = EvNorm(irreps_hidden, norm)
        self.node_lin2 = nn.Linear(dim, dim, bias=True)
        self.node_lin3 = IELin(irreps_hidden, irreps_hidden)
        self.edge_lin = nn.Linear(n_matrices, block_dim, bias=False)
        self.kernel_rbf = GaussianWavelet(n_matrices, edge_rbf_dim, eps=0.3, alpha=1.08)
        self.rbf_layer = nn.Linear(9 * n_matrices * edge_rbf_dim, attn_dim, bias=False)

    def embed_nodes(self, node_orb):
        h0 = self.node_lin1(node_orb)
        h1, g1 = self.norm(h0)
        h1 = self.activation(self.node_lin2(h1))
        return self.node_lin3(h0 + scalar_mul(g1, h1, self.irreps_hidden))

    def embed_edges(self, edge_orb):
        """(E, n_mat, 5, 5) -> lifted blocks (E, 5, 5, block_dim) and attention RBFs (E, attn_dim)."""
        blocks = edge_orb.permute(0, 2, 3, 1)  # (E, 5, 5, n_mat), OrbitAll's layout
        kernel = self.kernel_rbf(-torch.log(block_invariant(blocks) + 1e-6))  # (E, 3, 3, n_mat, n_rbf)
        rbf = self.rbf_layer((kernel + kernel.transpose(1, 2)).flatten(1))
        return self.edge_lin(blocks), rbf

    def forward(self, node_orb, edge_orb, unit_vec):
        """
        node_orb: (N, irreps_in.dim); edge_orb: (E, n_mat, 5, 5); unit_vec: (E, 3)
        Returns node (N, hidden.dim), edge (E, 5, 5, block_dim), rbf (E, attn_dim), sh (E, (lmax+1)^2).
        """
        node = self.embed_nodes(node_orb)
        edge, rbf = self.embed_edges(edge_orb)
        sh = o3.spherical_harmonics(list(range(self.lmax + 1)), unit_vec, normalize=True, normalization="norm")
        return node, edge, rbf, sh



class OrbitalEdges(NamedTuple):
    """Orbital-graph edge context shared by every layer of an OML model."""
    edge_index: torch.Tensor  # (2, E); edge (A, B) carries X_AB, A = edge_index[0]
    rev: torch.Tensor  # index of edge (B, A)
    lifted: torch.Tensor  # (E, 5, 5, block_dim) orbital blocks lifted to block_dim channels
    rbf: torch.Tensor  # (E, attn_dim) orbital-block invariants
    sh: torch.Tensor  # (E, (lmax+1)^2) spherical harmonics of A -> B


def reverse_edges(edge_index, n_nodes):
    """Index of edge (B, A) for every edge (A, B); the edge set must be symmetric."""
    key = edge_index[0] * n_nodes + edge_index[1]
    reverse_key = edge_index[1] * n_nodes + edge_index[0]
    order = torch.argsort(key)
    return order[torch.searchsorted(key[order], reverse_key)]


class OrbitalInput(nn.Module):
    """
    OrbNet-Equi embedding as the input stage of a non-UNiTE OML backbone, on the orbital
    graph (data.edge_index). Returns node features projected onto `irreps_out` and the
    shared OrbitalEdges context.

    Node features pass through e3nn's equivariant BatchNorm: the raw embedding is ~0.1
    (scalars) to ~1e-3 (l = 2), and NequIP shrinks such inputs ~10x per layer, while
    atom-type embeddings are unit scale. Edge invariants keep the embedding's own scale:
    normalising them to unit scale makes NequIP's radial MLPs blow up at initialisation.
    """

    def __init__(self, n_matrices, irreps_out, irreps_embed, **embedding_kwargs):
        super().__init__()
        self.embedding = OrbNetEquiEmbedding(node_irreps(n_matrices), irreps_embed, n_matrices,
                                             attn_dim=irreps_embed.num_irreps // 8, **embedding_kwargs)
        self.project = IELin(irreps_embed, irreps_out)
        self.node_norm = BatchNorm(irreps_out)
        self.n_edge = self.embedding.rbf_layer.out_features

    def forward(self, data):
        edge_index = data.edge_index
        vec = data.pos[edge_index[1]] - data.pos[edge_index[0]]
        node, lifted, rbf, sh = self.embedding(data.node_orb, data.edge_orb, vec / vec.norm(dim=-1, keepdim=True))
        edges = OrbitalEdges(edge_index, reverse_edges(edge_index, data.num_nodes), lifted, rbf, sh)
        return self.node_norm(self.project(node)), edges


class ChargeSpinEmbedding(nn.Module):
    """
    UMA's system embedding (fairchem models/uma, ChgSpinEmbedding with rand_emb and mix_csd,
    without the dataset embedding): learnable vectors for total charge (-100..100) and spin
    multiplicity (0..100, 0 = unknown), mixed by Linear + SiLU into one vector per molecule.
    The backbone adds it to the l = 0 features of every atom.
    """

    def __init__(self, channels):
        super().__init__()
        self.charge = nn.Embedding(201, channels)
        self.spin = nn.Embedding(101, channels)
        self.mix = nn.Linear(2 * channels, channels)

    def forward(self, charge, spin):
        return torch.nn.functional.silu(self.mix(torch.cat([self.charge(charge + 100), self.spin(spin)], dim=1)))
