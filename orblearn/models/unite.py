import torch
import torch.nn as nn

from ..interface.e3nn import metadata_to_irreps, polar_mask
from ..modules.decoding import OrbNetEquiDecoding
from ..modules.embedding import OrbNetEquiEmbedding, reverse_edges
from ..modules.graph_loader import node_irreps
from ..modules.message_passing import HIDDEN_METADATA, OrbNetEquiMessagePassing


class UNiTE(nn.Module):
    """
    OrbNet-Equi's UNiTE as an OrbLearn backbone, ported from OrbitAll's UNiTE to e3nn.
    Takes the shared orbital inputs (node_orb, edge_orb, edge_index) and returns
    per-atom features with irreps `self.irreps_out`.
    """

    def __init__(self, n_matrices=4, hidden_metadata=HIDDEN_METADATA, n_conv=4, n_decoding=4, attn_heads=8,
                 block_dim=8, edge_rbf_dim=16, enc_norm="batch", mp_norm="node", dec_norm="batch",
                 activation="swish", edge_shells=(2, 1, 0)):
        super().__init__()
        self.irreps_out = metadata_to_irreps(hidden_metadata)
        attn_dim = self.irreps_out.num_irreps // attn_heads
        self.embedding = OrbNetEquiEmbedding(
            node_irreps(n_matrices), self.irreps_out, n_matrices, edge_rbf_dim=edge_rbf_dim,
            attn_dim=attn_dim, block_dim=block_dim, norm=enc_norm, activation=activation, edge_shells=edge_shells,
        )
        self.message_passing = nn.ModuleList([
            OrbNetEquiMessagePassing(hidden_metadata, attn_dim=attn_dim, heads=attn_heads, block_dim=block_dim,
                                     norm=mp_norm, activation=activation, edge_shells=edge_shells)
            for _ in range(n_conv)
        ])
        self.decoding = nn.ModuleList([
            OrbNetEquiDecoding(hidden_metadata, norm=dec_norm, activation=activation) for _ in range(n_decoding)
        ])
        self.register_buffer("polar", polar_mask(self.irreps_out), persistent=False)

    def forward(self, data):
        edge_index = data.edge_index
        vec = data.pos[edge_index[1]] - data.pos[edge_index[0]]
        unit_vec = vec / vec.norm(dim=-1, keepdim=True)
        rev = reverse_edges(edge_index, data.num_nodes)

        node, edge, rbf, sh = self.embedding(data.node_orb, data.edge_orb, unit_vec)
        for layer in self.message_passing:
            node = layer(node, edge, rbf, sh, edge_index, rev)
        node = node * self.polar  # OrbitAll zeroes the pseudo-parity components before decoding
        for layer in self.decoding:
            node = layer(node)
        return node
