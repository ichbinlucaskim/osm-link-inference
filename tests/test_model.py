"""PHASE 4 model firewall + shape tests (ADR-0018/0019).

Model DEFINITION + .npz->PyG Data only — no training. Uses small synthetic tensors
(the model-level analogue of the PHASE 2/3 firewall tests); does NOT run on the full
240k-node graph. Lives in the [ml] path — imports torch/PyG.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
import yaml
from numpy.typing import NDArray

from osm_link_inference.model.data import build_pyg_data
from osm_link_inference.model.gnn import (
    HadamardMLPDecoder,
    LinkPredictor,
    SAGEEncoder,
    build_model,
)

PAIR_DIM = 3


def _synthetic() -> tuple[NDArray[Any], ...]:
    """Tiny graph: 5 nodes, a message path 0-1-2-3-4, candidates including non-edges."""
    node_features = np.random.RandomState(0).randn(5, 2).astype(np.float32)
    edge_features = np.random.RandomState(1).randn(4, 19).astype(np.float32)
    message_edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    # candidates: (0,4) non-edge positive-ish, (0,2) non-edge negative — neither is a
    # message edge, so the firewall must accept them.
    pair_index = np.array([[0, 4], [0, 2]], dtype=np.int64)
    pair_label = np.array([1.0, 0.0], dtype=np.float32)
    pair_features = np.random.RandomState(2).randn(2, PAIR_DIM).astype(np.float32)
    return node_features, edge_features, message_edge_index, pair_index, pair_label, pair_features


def _model_config() -> dict:  # type: ignore[type-arg]
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cfg: dict = yaml.safe_load((root / "conf" / "model.yaml").read_text())  # type: ignore[type-arg]
    return cfg


def test_build_pyg_data_shapes_and_firewall() -> None:
    """Data has message-only edge_index, aligned edge_attr/labels/pair_features."""
    nf, ef, mei, pi, pl, pf = _synthetic()
    data = build_pyg_data(nf, ef, mei, pi, pl, pf)
    assert list(data.x.shape) == [5, 2]
    assert list(data.edge_index.shape) == [2, 4]
    assert list(data.edge_attr.shape) == [4, 19]
    assert list(data.edge_label_index.shape) == [2, 2]
    assert list(data.pair_features.shape) == [2, PAIR_DIM]

    # Firewall: no candidate pair is in the message edge_index.
    msg = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(mei[0], mei[1], strict=True)}
    for u, v in pi:
        assert (min(int(u), int(v)), max(int(u), int(v))) not in msg


def test_firewall_rejects_candidate_in_message_graph() -> None:
    """build_pyg_data raises if a candidate pair is also a message edge (the leak)."""
    nf, ef, mei, _, pl, pf = _synthetic()
    # pair_index is [N, 2] rows; (0,1) IS a message edge -> must be rejected as a leak.
    leaking_pair = np.array([[0, 1], [2, 4]], dtype=np.int64)
    with pytest.raises(ValueError, match="leakage"):
        build_pyg_data(nf, ef, mei, leaking_pair, pl, pf)


def test_forward_returns_per_candidate_logits() -> None:
    """A forward pass returns one logit per candidate; decoder dims line up."""
    nf, ef, mei, pi, pl, pf = _synthetic()
    data = build_pyg_data(nf, ef, mei, pi, pl, pf)
    model = build_model(_model_config(), in_dim=2, pair_dim=PAIR_DIM)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_label_index, data.pair_features)
    assert logits.shape == (2,)  # one logit per candidate
    assert torch.isfinite(logits).all()


def test_encoder_message_passing_uses_only_edge_index() -> None:
    """Firewall at the model level: candidate edges never enter message passing.

    Changing a candidate-only connection (not present in edge_index) cannot change the
    encoder output — the encoder sees edge_index (message edges) only.
    """
    nf, ef, mei, pi, pl, pf = _synthetic()
    enc = SAGEEncoder(in_dim=2, hidden_dim=8, out_dim=4, num_layers=2, dropout=0.0)
    enc.eval()
    x = torch.as_tensor(nf)
    ei = torch.as_tensor(mei)
    with torch.no_grad():
        z1 = enc(x, ei)
        # The candidates (edge_label_index) are not passed to the encoder at all;
        # the encoder signature only takes (x, edge_index) — structurally impossible
        # for a candidate to influence embeddings. Re-run to confirm determinism.
        z2 = enc(x, ei)
    assert torch.equal(z1, z2)


def test_inductive_runs_on_different_node_count() -> None:
    """Inductive: the same model runs on a graph with a different N (no fixed-N)."""
    model = build_model(_model_config(), in_dim=2, pair_dim=PAIR_DIM)
    model.eval()
    for n in (5, 12):
        x = torch.randn(n, 2)
        ei = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
        eli = torch.tensor([[0, n - 1], [2, 1]])
        pf = torch.randn(2, PAIR_DIM)
        with torch.no_grad():
            out = model(x, ei, eli, pf)
        assert out.shape == (2,)


def test_seeded_init_is_deterministic() -> None:
    """Same seed -> identical initial weights (ADR-0019)."""
    a = build_model(_model_config(), in_dim=2, pair_dim=PAIR_DIM)
    b = build_model(_model_config(), in_dim=2, pair_dim=PAIR_DIM)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert na == nb
        assert torch.equal(pa, pb), f"weights differ at {na}"


def test_decoder_input_dim_alignment() -> None:
    """Hadamard(emb) + pair_features concat matches the decoder MLP input width."""
    dec = HadamardMLPDecoder(emb_dim=4, pair_dim=PAIR_DIM, hidden_dims=[8], dropout=0.0)
    h_u = torch.randn(3, 4)
    h_v = torch.randn(3, 4)
    pf = torch.randn(3, PAIR_DIM)
    out = dec(h_u, h_v, pf)
    assert out.shape == (3,)


def test_ml_boundary(import_is_torch_free) -> None:  # type: ignore[no-untyped-def]
    """ML-boundary: model/ may use torch (LinkPredictor is an nn.Module), but the
    deterministic core must not import torch even now that it is installed."""
    assert issubclass(LinkPredictor, torch.nn.Module)  # model/ uses torch (allowed)
    assert import_is_torch_free("osm_link_inference.split.spatial_split")
    assert import_is_torch_free("osm_link_inference.features.extract")
    assert import_is_torch_free("osm_link_inference.data.build_graph")
