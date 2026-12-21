import math

import torch
import torch.nn as nn

from ..interface.e3nn import channel_index, metadata_to_irreps, polar_mask
from ..nn.functional import invariant, scalar_mul
from ..nn.kernel_broadcast import KernelBroadcast
from ..nn.linear import IELin
from ..nn.norm import EvNorm
from ..o3.cg_coupler import CGPCoupler
from ..util.functional import resolve_activation

EDGE_METADATA = [2, 0, 1, 0]  # 2x0e + 1x1o slots of an orbital edge block
HIDDEN_METADATA = [128, 24, 48, 8, 24, 4, 12, 2, 6, 0]  # OrbNet-Equi / OrbitAll default node irreps


def to_slots(x, block_dim):
    """(..., (2*block)x0e + (block)x1o) e3nn layout -> (..., 5 slots, block)."""
    s = x[..., : 2 * block_dim].reshape(*x.shape[:-1], 2, block_dim)
    p = x[..., 2 * block_dim :].reshape(*x.shape[:-1], block_dim, 3).transpose(-1, -2)
    return torch.cat([s, p], dim=-2)


def from_slots(x):
    """(..., 5 slots, C) -> (2C)x0e + Cx1o in e3nn layout."""
    s = x[..., :2, :].flatten(-2)
    p = x[..., 2:, :].transpose(-1, -2).flatten(-2)
    return torch.cat([s, p], dim=-1)


class OrbNetEquiMessagePassing(nn.Module):
    """
    UNiTE message passing (OrbitAll BraKetInteraction) on edge lists.

    Edge e = (A, B) carries the block X_AB; A = edge_index[0] receives the message and
    `rev[e]` is the index of edge (B, A).
    """

    def __init__(self, hidden_metadata, attn_dim=32, heads=8, block_dim=8, norm="node", activation="swish"):
        super().__init__()
        self.irreps_node = metadata_to_irreps(hidden_metadata)
        self.attn_dim = attn_dim
        self.heads = heads
        self.block_dim = block_dim
        self.scale = 1.0 / math.sqrt(attn_dim)
        self.activation = resolve_activation(activation)
        n_node = self.irreps_node.num_irreps
        assert n_node == attn_dim * heads

        edge_meta = torch.tensor(EDGE_METADATA + [0] * (len(hidden_metadata) - len(EDGE_METADATA)))
        state_meta = edge_meta * block_dim
        msg_meta = edge_meta * block_dim * heads * 2
        self.irreps_state = metadata_to_irreps(state_meta)
        self.irreps_msg = metadata_to_irreps(msg_meta)

        self.msg_lin1 = nn.Linear(heads, heads, bias=True)
        self.msg_lin2 = nn.Linear(heads, heads, bias=True)

        self.state_lin1 = nn.Linear(n_node, int(state_meta[::2].sum()), bias=True)
        self.geo_broadcast = KernelBroadcast(state_meta[::2])
        self.state_lin2 = IELin(self.irreps_node, self.irreps_state)

        polar_counts = torch.as_tensor(hidden_metadata)[::2]
        self.geom_lin = nn.Linear(3 * block_dim * heads * 2, int(polar_counts.sum()), bias=False)
        self.geo_conv = KernelBroadcast(polar_counts)

        self.node_pre1 = IELin(self.irreps_msg, self.irreps_node)
        self.onsite_cg = CGPCoupler(hidden_metadata, msg_meta, trunc_in=False)
        self.node_pre2 = IELin(self.onsite_cg.irreps_out, self.irreps_node)
        self.norm = EvNorm(self.irreps_node, norm)
        self.node_post1 = nn.Linear(n_node, n_node, bias=True)
        self.node_post2 = nn.Linear(n_node, n_node, bias=True)

        self.register_buffer("node_channel", channel_index(self.irreps_node), persistent=False)
        self.register_buffer("polar", polar_mask(self.irreps_node), persistent=False)
        # message_state channels: s1 (block x 2), s2 (block x 2), p (block x 2)
        self.register_buffer("msg_slot_channel", torch.tensor([0, 1, 2, 2, 2]), persistent=False)

    def forward(self, node, edge, rbf, sh, edge_index, rev):
        dst, src = edge_index
        n_nodes, n_edges = node.shape[0], dst.shape[0]

        # Attention from channel-wise bra-ket products and the orbital RBFs
        prod = node[dst] * node[src]
        attn = prod.new_zeros(n_edges, self.irreps_node.num_irreps).index_add_(1, self.node_channel, prod)
        attn = attn.mul_(self.scale).view(n_edges, self.attn_dim, self.heads)
        attn = (attn * rbf.unsqueeze(-1)).sum(1)
        attn = self.activation(self.msg_lin1(attn))
        attn = self.activation(self.msg_lin2(attn))  # (E, heads)

        # Project the receiving node onto its orbital slots, then contract with X_AB
        node_inv = invariant(node, self.irreps_node)
        projected_geom = to_slots(self.geo_broadcast(sh, self.state_lin1(node_inv[dst])), self.block_dim)
        projected_node = to_slots(self.state_lin2(node), self.block_dim)[dst]
        state = projected_geom + projected_node  # (E, 5, block)
        ket = (state.unsqueeze(2) * edge).sum(1)  # (E, 5 slots of B, block)
        bra = ket[rev]
        message = torch.stack((bra, ket), dim=-1).flatten(-2)  # (E, 5, block*2)

        weighted = (message.unsqueeze(-1) * attn[:, None, None, :]).flatten(-2)  # (E, 5, block*2*heads)
        accum_state = message.new_zeros(n_nodes, *weighted.shape[1:]).index_add_(0, dst, weighted)
        accum_state = from_slots(accum_state)  # irreps_msg

        # Geometric messages at high l from message invariants
        msg_sq = message.pow(2)
        msg_sq = msg_sq.new_zeros(n_edges, 3, msg_sq.shape[-1]).index_add_(1, self.msg_slot_channel, msg_sq)
        msg_inv = ((msg_sq + 1e-8).sqrt() - 1e-4).flatten(1)  # (E, 3 * block * 2)
        attn_msg = (msg_inv.unsqueeze(-1) * attn.unsqueeze(1)).flatten(1)
        geom = self.geo_conv(sh, self.geom_lin(attn_msg))
        accum_geom = geom.new_zeros(n_nodes, geom.shape[-1]).index_add_(0, dst, geom)

        in_state = self.node_pre1(accum_state)
        in_state = in_state.index_add(1, self.polar.nonzero().squeeze(1), accum_geom)
        cgp_state = self.node_pre2(self.onsite_cg(node, accum_state))

        new_invariant, gauge = self.norm(in_state + cgp_state)
        new_invariant = self.activation(self.node_post2(self.activation(self.node_post1(new_invariant))))
        return node + scalar_mul(gauge, new_invariant, self.irreps_node)



class OrbitalInteraction(nn.Module):
    """
    UNiTE's BraKet layer applied to another backbone's node features: project them to
    UNiTE's hidden irreps, run OrbNetEquiMessagePassing on the orbital graph, and map the
    update back to `irreps_out` (default: the input irreps). Returns the update only.
    """

    def __init__(self, irreps_in, irreps_out=None, hidden_metadata=HIDDEN_METADATA, attn_heads=8, block_dim=8,
                 norm="node", activation="swish"):
        super().__init__()
        irreps_hidden = metadata_to_irreps(hidden_metadata)
        self.to_hidden = IELin(irreps_in, irreps_hidden)
        self.braket = OrbNetEquiMessagePassing(hidden_metadata, attn_dim=irreps_hidden.num_irreps // attn_heads,
                                               heads=attn_heads, block_dim=block_dim, norm=norm, activation=activation)
        self.from_hidden = IELin(irreps_hidden, irreps_out if irreps_out is not None else irreps_in)

    def forward(self, h, edges):
        x = self.to_hidden(h)
        update = self.braket(x, edges.lifted, edges.rbf, edges.sh, edges.edge_index, edges.rev) - x
        return self.from_hidden(update)
