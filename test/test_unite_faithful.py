"""
The e3nn UNiTE port must reproduce OrbitAll's torch-gauge UNiTE given the same
weights and the same molecule. Weights are copied from the reference; per-path CG
sign conventions are folded into the following linear layer.

Needs torch-gauge and the OrbitAll code (https://doi.org/10.5281/zenodo.24522144) on PYTHONPATH, so that
`torch_gauge` and `models.orbitall` import; skipped otherwise. Neither is distributed with OrbLearn.
"""
from orblearn.features.xtb import run_gfn1  # import before torch: torch's bundled libgomp is too old for tblite

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("torch_gauge")
pytest.importorskip("models.orbitall")

from torch_gauge.o3 import O3Tensor  # noqa: E402
from models.orbitall.config import AOConfig  # noqa: E402
from models.orbitall.models import o3 as oa_o3  # noqa: E402
from models.orbitall.models.model import OrbitAll  # noqa: E402

from orblearn.models.unite import UNiTE  # noqa: E402
from orblearn.modules.graph_loader import OrbitalGraphBuilder  # noqa: E402
from torch_gauge_reference import tg_to_e3nn, tg_to_e3nn_basis  # noqa: E402

torch.set_default_dtype(torch.float64)

Z = np.array([6, 8, 6, 8, 7, 9, 1, 1, 1, 1, 1])
POS = np.array([
    [0.00, 0.00, 0.00], [2.50, 0.30, 0.10], [3.90, -1.70, 0.40], [-1.20, 2.00, -0.30],
    [-1.40, -2.30, 0.20], [5.90, -1.20, 0.90], [-0.50, -3.90, 0.60], [-3.20, -2.20, -0.40],
    [3.60, -3.50, -0.60], [-2.90, 2.10, 0.70], [0.40, 0.20, -2.00],
])
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
N_CONV, N_DEC = 2, 2


def ielin_weights(tg_lin):
    """Effective per-(l,p) weight matrices of a torch-gauge IELin, probed with one-hot inputs."""
    meta_in, meta_out = tg_lin._metadata_in, tg_lin._metadata_out
    dim_in = int(sum(int(n) * (2 * (lp // 2) + 1) for lp, n in enumerate(meta_in)))
    off_in = np.cumsum([0] + [int(n) * (2 * (lp // 2) + 1) for lp, n in enumerate(meta_in)])
    off_out = np.cumsum([0] + [int(n) * (2 * (lp // 2) + 1) for lp, n in enumerate(meta_out)])
    weights = {}
    for lp in range(len(meta_in)):
        n_in, n_out, l = int(meta_in[lp]), int(meta_out[lp]), lp // 2
        if n_in == 0 or n_out == 0:
            continue
        probe = torch.zeros(n_in, dim_in)
        probe[torch.arange(n_in), off_in[lp] + l * n_in + torch.arange(n_in)] = 1  # m = 0 component
        out = tg_lin(O3Tensor(probe, (1,), metadata=meta_in.unsqueeze(0))).ten
        weights[lp] = out[:, off_out[lp] + l * n_out: off_out[lp] + (l + 1) * n_out]
    return weights


def copy_ielin(mine, tg_lin, row_signs=None):
    weights = ielin_weights(tg_lin)
    for (mul, ir), path in zip(mine.irreps_out, mine.paths):
        if path is None:
            continue
        lp = 2 * ir.l + (0 if ir.p == (-1) ** ir.l else 1)
        w = weights[lp].clone()
        if row_signs is not None:
            w = w * row_signs[lp].unsqueeze(1)
        mine.weights[path[2]].data.copy_(w)


def cg_channel_signs(mine, tg_cg, Q):
    """Sign per output channel of mine relative to the reference, per (l,p) block."""
    gen = torch.Generator().manual_seed(1)
    m1, m2, mo = tg_cg.metadata_in1, tg_cg.metadata_in2, tg_cg.metadata_out
    dim = lambda meta: int(sum(int(n) * (2 * (lp // 2) + 1) for lp, n in enumerate(meta)))
    x1 = torch.randn(64, dim(m1), generator=gen)
    x2 = torch.randn(64, dim(m2), generator=gen)
    ref = tg_cg(O3Tensor(x1, (1,), metadata=m1.unsqueeze(0)), O3Tensor(x2, (1,), metadata=m2.unsqueeze(0))).ten
    ref = tg_to_e3nn(ref, mo, Q)
    out = mine(tg_to_e3nn(x1, m1, Q), tg_to_e3nn(x2, m2, Q))
    signs, head = {}, 0
    for lp, n in enumerate(mo):
        n, l = int(n), lp // 2
        if n == 0:
            continue
        a = ref[:, head:head + n * (2 * l + 1)].reshape(64, n, -1)
        b = out[:, head:head + n * (2 * l + 1)].reshape(64, n, -1)
        s = torch.sign((a * b).sum((0, 2)))
        assert torch.allclose(a * s[None, :, None], b, atol=1e-10), f"CG block {lp} differs beyond sign"
        signs[lp] = s
        head += n * (2 * l + 1)
    return signs


def copy_linear(mine, ref):
    mine.weight.data.copy_(ref.weight.data)
    if ref.bias is not None:
        mine.bias.data.copy_(ref.bias.data)


def copy_weights(mine, ref, Q):
    emb, remb = mine.embedding, ref.embedding_lr
    copy_ielin(emb.node_lin1, remb.node_linear_layer1)
    copy_ielin(emb.node_lin3, remb.node_linear_layer3)
    copy_linear(emb.node_lin2, remb.node_linear_layer2)
    copy_linear(emb.edge_lin, remb.edge_linear_layer1)
    copy_linear(emb.rbf_layer, remb.rbf_layer)
    emb.kernel_rbf.freq.data.copy_(remb.kernel_rbf.freq.data)
    emb.norm.betainv.data.copy_(remb.norm1.betainv.data)
    for mp, rmp in zip(mine.message_passing, ref.interaction_layers):
        for a, b in [("msg_lin1", "msg_layer1"), ("msg_lin2", "msg_layer2"), ("state_lin1", "state_layer0"),
                     ("geom_lin", "geo_layer"), ("node_post1", "node_post1"), ("node_post2", "node_post2")]:
            copy_linear(getattr(mp, a), getattr(rmp, b))
        copy_ielin(mp.state_lin2, rmp.state_layer1)
        copy_ielin(mp.node_pre1, rmp.node_pre1)
        copy_ielin(mp.node_pre2, rmp.node_pre3, cg_channel_signs(mp.onsite_cg, rmp.onsite_cg1, Q))
        mp.norm.betainv.data.copy_(rmp.norm.betainv.data)
    for dec, rdec in zip(mine.decoding, ref.decodings):
        for name in ["pre1", "pre2", "post1", "post2"]:
            copy_linear(getattr(dec, name), getattr(rdec, name))
        copy_ielin(dec.preg, rdec.preg)
        copy_ielin(dec.postg, rdec.postg, cg_channel_signs(dec.onsite_cg, rdec.onsite_cg, Q))
        dec.norm1.betainv.data.copy_(rdec.norm1.betainv.data)
        dec.norm2.betainv.data.copy_(rdec.norm2.betainv.data)


def test_unite_matches_orbitall():
    torch.manual_seed(0)
    out = run_gfn1(Z, POS)
    mats = torch.tensor(np.stack([out[m] for m in "FPSH"]))
    z = torch.tensor(Z)
    pos = torch.tensor(POS)

    cfg = AOConfig(ndim=4, edim=4, one_body_features=list("FPSH"), two_body_features=list("FPSH"),
                   n_conv=N_CONV, n_decoding=N_DEC, cg_precision=torch.float64)
    mol = SimpleNamespace(feat_2body=mats.permute(1, 2, 0), z=z, pos=pos,
                          symbols=[SYMBOLS[int(a)] for a in Z], charge=torch.tensor([0.0]))
    oa_o3.GraphLoader(cfg, load_onebody=False)(mol, low_memory=False, padding_size=len(Z))
    vl = mol.lr_vl
    vl.to("cpu")
    ref = OrbitAll(cfg).eval()

    mine = UNiTE(n_matrices=4, n_conv=N_CONV, n_decoding=N_DEC).eval()
    Q = tg_to_e3nn_basis(4)
    copy_weights(mine, ref, Q)
    meta = ref._metadata_1body_o3

    node_orb, edge_index, edge_orb = OrbitalGraphBuilder()(z, mats)
    data = SimpleNamespace(node_orb=node_orb, edge_orb=edge_orb, edge_index=edge_index,
                           pos=pos, num_nodes=len(Z))

    with torch.no_grad():
        ref.embedding_lr(vl)
        for k, layer in enumerate(ref.interaction_layers):
            layer(vl, k + 1)
        ref_nodes = [tg_to_e3nn(vl.ndata[f"node_{k}"].ten, meta, Q) for k in range(N_CONV + 1)]
        atom_out = vl.ndata[f"node_{N_CONV}"]
        atom_out.ten[..., atom_out.rep_layout[0][3] == -1] = 0
        for layer in ref.decodings:
            atom_out = layer(atom_out)
        ref_final = tg_to_e3nn(atom_out.ten, meta, Q)

        from orblearn.modules.embedding import reverse_edges
        vec = pos[edge_index[1]] - pos[edge_index[0]]
        node, edge, rbf, sh = mine.embedding(node_orb, edge_orb, vec / vec.norm(dim=-1, keepdim=True))
        mine_nodes = [node]
        rev = reverse_edges(edge_index, len(Z))
        for layer in mine.message_passing:
            node = layer(node, edge, rbf, sh, edge_index, rev)
            mine_nodes.append(node)
        final = mine(data)

    for k, (a, b) in enumerate(zip(ref_nodes, mine_nodes)):
        err = (a - b).abs().max().item()
        assert err < 1e-8 * max(1.0, a.abs().max().item()), f"node_{k}: max abs diff {err}"
    err = (ref_final - final).abs().max().item()
    assert err < 1e-8 * max(1.0, ref_final.abs().max().item()), f"final: max abs diff {err}"
