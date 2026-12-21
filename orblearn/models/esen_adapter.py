"""
eSEN (vendored original release, see models/esen) as an OrbLearn backbone.

AML: upstream model on a radius graph (distance RBFs and atom-type node and edge
embeddings in x_edge). OML: orbital graph; x_edge is a linear map of the orbital-block
invariants (same width, no distance basis, no atomic numbers); optional distance envelope
(ablation); UNiTE's BraKet layer injects orbital edge information (see models/base.py).
In replace mode it takes the place of the edge-wise half of each block; the atom-wise
half is kept.
"""
import torch
import torch.nn as nn
from torch_cluster import radius_graph

from ..modules.embedding import ChargeSpinEmbedding
from .base import OrbLearnBackbone
from .equiformer import from_e3nn_layout, so3_irreps, to_e3nn_layout
from .esen.esen import eSEN_Backbone


class ESEN(OrbLearnBackbone):
    def __init__(self, orbital=True, n_matrices=4, placement="interleave", envelope=False, envelope_cutoff=15.0,
                 r_max=5.0, sphere_channels=128, lmax=2, mmax=2, num_layers=4, hidden_channels=128,
                 edge_channels=128, num_distance_basis=512, norm_type="rms_norm_sh", act_type="s2",
                 mlp_type="grid", embedding_kwargs=None, charge_spin=False, **kwargs):
        # Defaults follow the upstream eSEN_Backbone signature; not tuned for QM9.
        super().__init__()
        self.r_max = r_max
        self.lmax = lmax
        self.channels = sphere_channels
        self.model = eSEN_Backbone(
            sphere_channels=sphere_channels, lmax=lmax, mmax=mmax, otf_graph=False, use_pbc=False,
            cutoff=envelope_cutoff if orbital else r_max, edge_channels=edge_channels,
            num_distance_basis=num_distance_basis, direct_forces=True, regress_forces=False,
            num_layers=num_layers, hidden_channels=hidden_channels, norm_type=norm_type, act_type=act_type,
            mlp_type=mlp_type, use_envelope=envelope if orbital else False, **kwargs,
        )
        if orbital:
            del self.model.sphere_embedding, self.model.source_embedding, self.model.target_embedding
            del self.model.distance_expansion
            self.orbital_edge = nn.Linear(32, self.model.edge_channels_list[0])
        # AML only: in OML, charge and spin reach the model through the spin-polarized matrices
        self.charge_spin = ChargeSpinEmbedding(sphere_channels) if charge_spin and not orbital else None
        self.irreps_node = self.irreps_out = so3_irreps(lmax, sphere_channels)
        self.setup_orbital(orbital, n_matrices, num_layers, placement, embedding_kwargs)
        if orbital and placement == "replace":
            for block in self.model.blocks:
                del block.edge_wise  # replaced by the orbital BraKet update

    def embed(self, data, orbital_node, edges):
        model = self.model
        if edges is None:
            edge_index = radius_graph(data.pos, r=self.r_max, batch=data.batch, max_num_neighbors=1000)
        else:
            edge_index = edges.edge_index
        source, target = edge_index
        vec = data.pos[source] - data.pos[target]
        dist = vec.norm(dim=-1)
        _, wigner, wigner_inv = model.get_rotmat_and_wigner(vec)
        if edges is None:
            x = data.pos.new_zeros(data.num_nodes, (self.lmax + 1) ** 2, self.channels)
            x[:, 0, :] = model.sphere_embedding(data.z)
            if self.charge_spin is not None:
                x[:, 0, :] = x[:, 0, :] + self.charge_spin(data.charge, data.spin)[data.batch]
            x_edge = torch.cat([model.distance_expansion(dist), model.source_embedding(data.z[source]),
                                model.target_embedding(data.z[target])], dim=1)
        else:
            x = from_e3nn_layout(orbital_node, self.lmax, self.channels)
            x_edge = self.orbital_edge(edges.rbf)
        x = model.edge_degree_embedding(x, x_edge, dist, edge_index, wigner_inv)
        return dict(x=x, x_edge=x_edge, dist=dist, edge_index=edge_index, wigner=wigner, wigner_inv=wigner_inv)

    def layer(self, i, state, orbital=None, edges=None):
        block = self.model.blocks[i]
        if orbital is None:
            x = block(state["x"], state["x_edge"], state["dist"], state["edge_index"], state["wigner"],
                      state["wigner_inv"], node_offset=0)
        else:
            x = state["x"]
            h = to_e3nn_layout(block.norm_1(x))
            x = x + from_e3nn_layout(orbital(h, edges), self.lmax, self.channels)
            x = x + block.atom_wise(block.norm_2(x))
        return {**state, "x": x}

    def node_features(self, state):
        return to_e3nn_layout(state["x"])

    def set_node_features(self, state, h):
        return {**state, "x": from_e3nn_layout(h, self.lmax, self.channels)}

    def output(self, state):
        return to_e3nn_layout(self.model.norm(state["x"]))
