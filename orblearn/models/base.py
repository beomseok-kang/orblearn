"""
Generic OrbLearn backbone driver.

AML: the backbone runs as upstream on a radius graph. OML: the backbone runs on the
orbital graph with OrbNet-Equi inputs (no atomic numbers, no distance features), and
UNiTE's BraKet layer (OrbitalInteraction) injects the orbital edge information:

    placement="interleave": after every backbone layer, h <- h + BraKet(h)
    placement="embedding":  once, after the embedding
    placement="replace":    in every layer, the BraKet update replaces the layer's own
                            message term; the layer's node-wise part is kept

A backbone subclass implements:
    embed(data, orbital_node, edges) -> state   (orbital_node/edges are None in AML)
    layer(i, state, orbital=None, edges=None) -> state
        orbital/edges are given only in replace mode: use orbital(h, edges) in place
        of the layer's message term
    node_features(state), set_node_features(state, h)   e3nn layout, irreps self.irreps_node
    output(state)                                        e3nn layout, irreps self.irreps_out
    message_irreps(i)   irreps of the message term in replace mode (default irreps_node)
"""
import torch.nn as nn

from ..modules.embedding import OrbitalInput
from ..modules.graph_loader import MINIMAL_SHELLS
from ..modules.message_passing import HIDDEN_METADATA, OrbitalInteraction
from ..interface.e3nn import metadata_to_irreps

PLACEMENTS = ("interleave", "embedding", "replace")


class OrbLearnBackbone(nn.Module):
    def setup_orbital(self, orbital, n_matrices, num_layers, placement, embedding_kwargs=None,
                      edge_shells=MINIMAL_SHELLS):
        """Call at the end of the subclass __init__, once irreps_node is known."""
        assert placement in PLACEMENTS, placement
        self.orbital = orbital
        self.num_layers = num_layers
        self.placement = placement
        if not orbital:
            return
        self.orbital_input = OrbitalInput(n_matrices, self.irreps_node, metadata_to_irreps(HIDDEN_METADATA),
                                          edge_shells=edge_shells, **(embedding_kwargs or {}))
        if placement == "embedding":
            self.orbital_layers = nn.ModuleList([OrbitalInteraction(self.irreps_node, edge_shells=edge_shells)])
        elif placement == "interleave":
            self.orbital_layers = nn.ModuleList([OrbitalInteraction(self.irreps_node, edge_shells=edge_shells)
                                                 for _ in range(num_layers)])
        else:
            self.orbital_layers = nn.ModuleList([OrbitalInteraction(self.irreps_node, self.message_irreps(i),
                                                                    edge_shells=edge_shells)
                                                 for i in range(num_layers)])

    def message_irreps(self, i):
        return self.irreps_node

    def forward(self, data):
        if not self.orbital:
            state = self.embed(data, None, None)
            for i in range(self.num_layers):
                state = self.layer(i, state)
            return self.output(state)

        node, edges = self.orbital_input(data)
        state = self.embed(data, node, edges)
        if self.placement == "embedding":
            state = self.add_orbital_update(state, 0, edges)
        for i in range(self.num_layers):
            if self.placement == "replace":
                state = self.layer(i, state, self.orbital_layers[i], edges)
            else:
                state = self.layer(i, state)
            if self.placement == "interleave":
                state = self.add_orbital_update(state, i, edges)
        return self.output(state)

    def add_orbital_update(self, state, k, edges):
        h = self.node_features(state)
        return self.set_node_features(state, h + self.orbital_layers[k](h, edges))
