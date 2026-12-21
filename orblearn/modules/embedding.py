from typing import NamedTuple

import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import BatchNorm

from ..modules.graph_loader import MINIMAL_SHELLS, node_irreps, slot_channel
from ..nn.linear import IELin
from ..nn.norm import EvNorm
from ..nn.rbf import GaussianWavelet
from ..nn.functional import scalar_mul
from ..util.functional import resolve_activation

# Padded edge-block slots 2x0e + 1x1o grouped into channels: s1, s2, p.
SLOT_CHANNEL = slot_channel(MINIMAL_SHELLS)


def block_invariant(blocks, eps=1e-4, channel=SLOT_CHANNEL):
    """(E, S, S, n_mat) -> (E, C, C, n_mat): norm of every (bra channel, ket channel) sub-block."""
    idx = channel.to(blocks.device)
    n_channels = int(idx.max()) + 1
    sq = blocks.pow(2)
    sq = sq.new_zeros(sq.shape[0], n_channels, sq.shape[2], sq.shape[-1]).index_add_(1, idx, sq)
    sq = sq.new_zeros(sq.shape[0], n_channels, n_channels, sq.shape[-1]).index_add_(2, idx, sq)
    return (sq + eps**2).sqrt() - eps


class OrbNetEquiEmbedding(nn.Module):
    """
    UNiTE embedding (OrbitAll EmbeddingSO3) on edge lists.

    Nodes: diagonal-reduction irreps -> hidden irreps. Edges: attention RBFs from the
    log-norms of the orbital blocks, block features lifted to `block_dim` channels,
    and spherical harmonics of the A->B unit vectors.
    """

    def __init__(self, irreps_in, irreps_hidden, n_matrices, edge_rbf_dim=16, attn_dim=32, block_dim=8,
                 norm="batch", activation="swish", edge_shells=MINIMAL_SHELLS):
        super().__init__()
        dim = irreps_hidden.num_irreps
        self.register_buffer("slot_channel", slot_channel(edge_shells), persistent=False)
        n_channels = sum(edge_shells)
        self.irreps_hidden = irreps_hidden
        self.lmax = irreps_hidden.lmax
        self.activation = resolve_activation(activation)
        self.node_lin1 = IELin(irreps_in, irreps_hidden)
        self.norm = EvNorm(irreps_hidden, norm)
        self.node_lin2 = nn.Linear(dim, dim, bias=True)
        self.node_lin3 = IELin(irreps_hidden, irreps_hidden)
        self.edge_lin = nn.Linear(n_matrices, block_dim, bias=False)
        self.kernel_rbf = GaussianWavelet(n_matrices, edge_rbf_dim, eps=0.3, alpha=1.08)
        self.rbf_layer = nn.Linear(n_channels**2 * n_matrices * edge_rbf_dim, attn_dim, bias=False)

    def embed_nodes(self, node_orb):
        h0 = self.node_lin1(node_orb)
        h1, g1 = self.norm(h0)
        h1 = self.activation(self.node_lin2(h1))
        return self.node_lin3(h0 + scalar_mul(g1, h1, self.irreps_hidden))

    def embed_edges(self, edge_orb):
        """(E, n_mat, S, S) -> lifted blocks (E, S, S, block_dim) and attention RBFs (E, attn_dim)."""
        blocks = edge_orb.permute(0, 2, 3, 1)  # (E, S, S, n_mat), OrbitAll's layout
        kernel = self.kernel_rbf(-torch.log(block_invariant(blocks, channel=self.slot_channel) + 1e-6))  # (E, C, C, n_mat, n_rbf)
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

    def __init__(self, n_matrices, irreps_out, irreps_embed, edge_shells=MINIMAL_SHELLS, **embedding_kwargs):
        super().__init__()
        self.embedding = OrbNetEquiEmbedding(node_irreps(n_matrices), irreps_embed, n_matrices,
                                             attn_dim=irreps_embed.num_irreps // 8, edge_shells=edge_shells,
                                             **embedding_kwargs)
        self.project = IELin(irreps_embed, irreps_out)
        self.node_norm = BatchNorm(irreps_out)
        self.n_edge = self.embedding.rbf_layer.out_features

    def forward(self, data):
        edge_index = data.edge_index
        vec = data.pos[edge_index[1]] - data.pos[edge_index[0]]
        node, lifted, rbf, sh = self.embedding(data.node_orb, data.edge_orb, vec / vec.norm(dim=-1, keepdim=True))
        edges = OrbitalEdges(edge_index, reverse_edges(edge_index, data.num_nodes), lifted, rbf, sh)
        return self.node_norm(self.project(node)), edges
