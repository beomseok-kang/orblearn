"""
EquiformerV3 (vendored, see models/equiformer_v3) as an OrbLearn backbone.

AML: upstream model on a radius graph (distance RBFs, atom-type node and edge embeddings).
OML: orbital graph; the radial functions take the orbital-block invariants instead of a
distance basis; no atomic numbers; optional distance envelope (ablation); UNiTE's BraKet
layer injects orbital edge information (see models/base.py). In replace mode it takes
the place of the graph attention; the FFN half of each block is kept.
"""
import torch
from e3nn import o3
from torch_cluster import radius_graph

from ..modules.embedding import ChargeSpinEmbedding
from .base import OrbLearnBackbone
from .equiformer_v3.equiformer_v3 import EquiformerV3_OC

ORBITAL_GRAPH_DEGREE = 17.45  # atom-weighted mean degree of the orbital graph, QM9 debug training subset
RADIUS_GRAPH_DEGREE = 15.5  # within 5 A, same subset


def so3_irreps(lmax, channels):
    """SO(3)-only features labelled with polar parity (-1)^l for the shared heads."""
    return o3.Irreps([(channels, (l, (-1) ** l)) for l in range(lmax + 1)])


def to_e3nn_layout(x):
    """(N, (lmax+1)^2, C) -> (N, sum_l C*(2l+1)) channel-major per l."""
    lmax = int(x.shape[1] ** 0.5) - 1
    return torch.cat([x[:, l * l:(l + 1) ** 2, :].transpose(1, 2).flatten(1) for l in range(lmax + 1)], dim=1)


def from_e3nn_layout(x, lmax, channels):
    """Inverse of to_e3nn_layout for so3_irreps(lmax, channels)."""
    out, head = [], 0
    for l in range(lmax + 1):
        d = 2 * l + 1
        out.append(x[:, head:head + channels * d].view(-1, channels, d).transpose(1, 2))
        head += channels * d
    return torch.cat(out, dim=1)


class EquiformerV3(OrbLearnBackbone):
    def __init__(self, orbital=True, n_matrices=4, placement="interleave", envelope=False, envelope_cutoff=15.0,
                 r_max=5.0, num_layers=6, num_channels=128, lmax=4, mmax=2, num_heads=8, attn_hidden_channels=64,
                 attn_alpha_channels=64, attn_value_channels=16, ffn_hidden_channels=512, edge_channels=128,
                 num_radial_basis=128, attn_grid_resolution_list=(14, 8), ffn_grid_resolution_list=(14, 14),
                 avg_num_nodes=18.0, embedding_kwargs=None, charge_spin=False, **kwargs):
        super().__init__()
        self.r_max = r_max
        self.lmax = lmax
        self.channels = num_channels
        n_orbital_rbf = 32  # OrbitalInput edge invariants (UNiTE attention dimension)
        self.model = EquiformerV3_OC(
            use_pbc=False, otf_graph=False, regress_forces=False, direct_prediction=True,
            max_radius=envelope_cutoff if orbital else r_max, max_neighbors=1000,
            num_radial_basis=n_orbital_rbf if orbital else num_radial_basis,
            num_layers=num_layers, num_channels=num_channels, lmax=lmax, mmax=mmax, num_heads=num_heads,
            attn_hidden_channels=attn_hidden_channels, attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels, ffn_hidden_channels=ffn_hidden_channels,
            edge_channels=edge_channels, attn_grid_resolution_list=list(attn_grid_resolution_list),
            ffn_grid_resolution_list=list(ffn_grid_resolution_list), use_atom_edge_embedding=not orbital,
            use_envelope=envelope if orbital else True, avg_num_nodes=avg_num_nodes,
            avg_degree=ORBITAL_GRAPH_DEGREE if orbital else RADIUS_GRAPH_DEGREE, **kwargs,
        )
        del self.model.energy_block
        if orbital:
            del self.model.sphere_embedding, self.model.distance_expansion
        # AML only: in OML, charge and spin reach the model through the spin-polarized matrices
        self.charge_spin = ChargeSpinEmbedding(num_channels) if charge_spin and not orbital else None
        self.irreps_node = self.irreps_out = so3_irreps(lmax, num_channels)
        self.setup_orbital(orbital, n_matrices, num_layers, placement, embedding_kwargs)
        if orbital and placement == "replace":
            for block in self.model.blocks:
                del block.ga  # graph attention is replaced by the orbital BraKet update

    def embed(self, data, orbital_node, edges):
        model = self.model
        model.batch_size, model.dtype, model.device = data.num_graphs, data.pos.dtype, data.pos.device
        if edges is None:
            edge_index = radius_graph(data.pos, r=self.r_max, batch=data.batch, max_num_neighbors=1000)
        else:
            edge_index = edges.edge_index
        source, target = edge_index
        vec = data.pos[source] - data.pos[target]
        dist = vec.norm(dim=-1)
        if edges is None:
            rbf, envelope = model._forward_edge(dist, vec)
            x = model._forward_embedding(data.z, rbf, edge_index, envelope)
            if self.charge_spin is not None:
                system = self.charge_spin(data.charge, data.spin)[data.batch]
                x = torch.cat([x[:, :1] + system.unsqueeze(1), x[:, 1:]], dim=1)
        else:
            model.so3_rotation.set_wigner(model._init_edge_rot_mat(vec))
            envelope = model.envelope_func(dist) if model.envelope_func is not None else None
            rbf = edges.rbf
            x = from_e3nn_layout(orbital_node, self.lmax, self.channels)
            x = x + model.edge_degree_embedding(data.z, rbf, edge_index, envelope)
        return dict(x=x, z=data.z, rbf=rbf, edge_index=edge_index, envelope=envelope, batch=data.batch)

    def layer(self, i, state, orbital=None, edges=None):
        block = self.model.blocks[i]
        z, ei = state["z"], state["edge_index"]
        if orbital is None:
            x = block(state["x"], z[ei[0]], z[ei[1]], state["rbf"], ei, state["envelope"], state["batch"])
        else:
            x = state["x"]
            h = to_e3nn_layout(block.norm_1(x))
            x = x + from_e3nn_layout(orbital(h, edges), self.lmax, self.channels)
            residual = x if block.ffn_shortcut is None else block.ffn_shortcut(x)
            x = block.ffn(block.norm_2(x)) + residual
        return {**state, "x": x}

    def node_features(self, state):
        return to_e3nn_layout(state["x"])

    def set_node_features(self, state, h):
        return {**state, "x": from_e3nn_layout(h, self.lmax, self.channels)}

    def output(self, state):
        return to_e3nn_layout(self.model.norm(state["x"]))
