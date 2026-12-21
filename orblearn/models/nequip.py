"""
NequIP (mir-group/nequip 0.19) as an OrbLearn backbone.

AML: upstream model on a radius graph (atom-type embedding, Bessel distance embedding with
polynomial cutoff). OML: orbital graph; node features from the OrbNet-Equi embedding (their
0e part also serves as node attributes); the edge embedding feeding the radial MLPs is the
orbital-block invariants (no distance basis, no atomic numbers), optionally times a
polynomial distance envelope (ablation); UNiTE's BraKet layer injects orbital edge
information (see models/base.py). In replace mode it takes the place of the convolution's
message term; the self-connection and gate nonlinearity are kept.
"""
import math

import torch
import torch.nn as nn
from e3nn import o3
from nequip.data import AtomicDataDict
from nequip.nn import ApplyFactor, ConvNetLayer, GraphModuleMixin, SequentialGraphNetwork
from nequip.nn.embedding import (
    BesselEdgeLengthEncoding,
    EdgeLengthNormalizer,
    NodeTypeEmbed,
    PolynomialCutoff,
    SphericalHarmonicEdgeAttrs,
)
from nequip.nn.utils import with_edge_vectors_
from torch_cluster import radius_graph

from .base import OrbLearnBackbone

TYPE_NAMES = ["H", "C", "N", "O", "F"]
Z_TO_TYPE = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}
ORB_NODE_KEY = "orb_node"
ORB_EDGE_KEY = "orb_edge"
ORBITAL_GRAPH_DEGREE = 17.45  # atom-weighted mean degree of the orbital graph, QM9 debug training subset
RADIUS_GRAPH_DEGREE = 15.5  # within 5 A, same subset


class OrbitalNodeInput(GraphModuleMixin, nn.Module):
    """Takes precomputed orbital node features; their 0e part also serves as NequIP's node attributes."""

    def __init__(self, irreps_node, n_edge_invariants):
        super().__init__()
        self.n_scalars = irreps_node[0].mul if irreps_node[0].ir == (0, 1) else 0
        self._init_irreps(
            irreps_in={ORB_NODE_KEY: irreps_node, ORB_EDGE_KEY: o3.Irreps(f"{n_edge_invariants}x0e")},
            irreps_out={
                AtomicDataDict.NODE_FEATURES_KEY: irreps_node,
                AtomicDataDict.NODE_ATTRS_KEY: o3.Irreps(f"{self.n_scalars}x0e"),
            },
        )

    def forward(self, data):
        data[AtomicDataDict.NODE_FEATURES_KEY] = data[ORB_NODE_KEY]
        data[AtomicDataDict.NODE_ATTRS_KEY] = data[ORB_NODE_KEY][:, : self.n_scalars]
        return data


class OrbitalEdgeEmbedding(GraphModuleMixin, nn.Module):
    """Edge embedding = orbital-block invariants, optionally times a polynomial envelope in distance."""

    def __init__(self, irreps_in, envelope_cutoff=None, polynomial_cutoff_p=6):
        super().__init__()
        self.envelope_cutoff = envelope_cutoff
        self.cutoff = PolynomialCutoff(polynomial_cutoff_p)
        self._init_irreps(irreps_in=irreps_in,
                          irreps_out={AtomicDataDict.EDGE_EMBEDDING_KEY: irreps_in[ORB_EDGE_KEY]})

    def forward(self, data):
        embedding = data[ORB_EDGE_KEY]
        if self.envelope_cutoff is not None:
            data = with_edge_vectors_(data, with_lengths=True)
            embedding = embedding * self.cutoff(data[AtomicDataDict.EDGE_LENGTH_KEY] / self.envelope_cutoff)
        data[AtomicDataDict.EDGE_EMBEDDING_KEY] = embedding
        return data


class NequIP(OrbLearnBackbone):
    def __init__(self, orbital=True, n_matrices=4, edge_shells=(2, 1, 0), placement="interleave", envelope=False, envelope_cutoff=15.0,
                 r_max=5.0, num_layers=4, l_max=2, parity=True, num_features=64, radial_mlp_depth=2,
                 radial_mlp_width=64, num_bessels=8, polynomial_cutoff_p=6, type_embed_num_features=64,
                 embedding_kwargs=None):
        super().__init__()
        self.r_max = r_max
        hidden = o3.Irreps([(num_features, (l, p)) for l in range(l_max + 1)
                            for p in ((1, -1) if parity else ((-1) ** l,))])
        if orbital:
            first = OrbitalNodeInput(hidden, 32)
            spharm = SphericalHarmonicEdgeAttrs(irreps_edge_sh=o3.Irreps.spherical_harmonics(l_max),
                                                irreps_in=first.irreps_out)
            edge = OrbitalEdgeEmbedding(spharm.irreps_out, envelope_cutoff if envelope else None, polynomial_cutoff_p)
            modules = {"input": first, "spharm": spharm, "edge": edge}
        else:
            first = NodeTypeEmbed(type_names=TYPE_NAMES, num_features=type_embed_num_features)
            spharm = SphericalHarmonicEdgeAttrs(irreps_edge_sh=o3.Irreps.spherical_harmonics(l_max),
                                                irreps_in=first.irreps_out)
            edge_norm = EdgeLengthNormalizer(r_max=r_max, type_names=TYPE_NAMES, irreps_in=spharm.irreps_out)
            bessel = BesselEdgeLengthEncoding(num_bessels=num_bessels, cutoff=PolynomialCutoff(polynomial_cutoff_p),
                                              irreps_in=edge_norm.irreps_out)
            factor = ApplyFactor(in_field=AtomicDataDict.EDGE_EMBEDDING_KEY, factor=2 * math.pi / r_max**2,
                                 irreps_in=bessel.irreps_out)
            modules = {"input": first, "spharm": spharm, "edge_norm": edge_norm, "bessel": bessel, "factor": factor}
        self.prefix = SequentialGraphNetwork(modules)

        irreps = self.prefix.irreps_out
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = ConvNetLayer(
                irreps_in=irreps,
                feature_irreps_hidden=hidden,
                convolution_kwargs=dict(
                    radial_mlp_depth=radial_mlp_depth, radial_mlp_width=radial_mlp_width,
                    use_sc=i != 0, is_first_layer=i == 0, type_names=TYPE_NAMES,
                    avg_num_neighbors=ORBITAL_GRAPH_DEGREE if orbital else RADIUS_GRAPH_DEGREE,
                ),
            )
            self.layers.append(layer)
            irreps = layer.irreps_out
        # With scalar-only AML inputs NequIP's layers may not produce every hidden irrep.
        self.irreps_out = irreps[AtomicDataDict.NODE_FEATURES_KEY]
        self.irreps_node = hidden
        if orbital:
            assert all(layer.irreps_out[AtomicDataDict.NODE_FEATURES_KEY] == hidden for layer in self.layers)
        self.setup_orbital(orbital, n_matrices, num_layers, placement, embedding_kwargs, edge_shells)
        if orbital and placement == "replace":
            for layer in self.layers:  # message path replaced by the orbital BraKet update; self-connection kept
                del layer.conv.linear_1, layer.conv.tp_scatter, layer.conv.edge_mlp, layer.conv.linear_2

    def message_irreps(self, i):
        return self.layers[i].conv.irreps_out[AtomicDataDict.NODE_FEATURES_KEY]

    def embed(self, data, orbital_node, edges):
        if edges is None:
            # NequIP sums messages from edge_index[1] onto edge_index[0]; radius_graph gives (source, target).
            edge_index = radius_graph(data.pos, r=self.r_max, batch=data.batch, max_num_neighbors=1000).flip(0)
        else:
            edge_index = edges.edge_index
        types = torch.zeros_like(data.z)
        for z, t in Z_TO_TYPE.items():
            types[data.z == z] = t
        state = {
            AtomicDataDict.POSITIONS_KEY: data.pos,
            AtomicDataDict.EDGE_INDEX_KEY: edge_index,
            AtomicDataDict.ATOM_TYPE_KEY: types,
            AtomicDataDict.BATCH_KEY: data.batch,
            AtomicDataDict.NUM_NODES_KEY: torch.bincount(data.batch, minlength=data.num_graphs),
        }
        if edges is not None:
            state[ORB_NODE_KEY] = orbital_node
            state[ORB_EDGE_KEY] = edges.rbf
        return self.prefix(state)

    def layer(self, i, state, orbital=None, edges=None):
        layer = self.layers[i]
        if orbital is None:
            return layer(state)
        x = state[AtomicDataDict.NODE_FEATURES_KEY]
        out = orbital(x, edges)
        if layer.conv.sc is not None:
            out = out + layer.conv.sc(x, state[AtomicDataDict.NODE_ATTRS_KEY])
        out = layer.equivariant_nonlin(out)
        state[AtomicDataDict.NODE_FEATURES_KEY] = x + out if layer.resnet else out
        return state

    def node_features(self, state):
        return state[AtomicDataDict.NODE_FEATURES_KEY]

    def set_node_features(self, state, h):
        state[AtomicDataDict.NODE_FEATURES_KEY] = h
        return state

    def output(self, state):
        return state[AtomicDataDict.NODE_FEATURES_KEY]
