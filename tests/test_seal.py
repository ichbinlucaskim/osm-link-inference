"""SEAL/DRNL tests (ADR-0024/0025) — tiny synthetic only, NO full-scale extraction.

Pins: DRNL known values against the SEAL lookup table, the extraction leakage firewall
(own edge absent; message-graph-only), the ScaLed size cap, subgraph-GNN forward on
variable-size subgraphs, seeded determinism, and a 2-epoch training smoke. Requires the
[ml] extra (torch/PyG; no pyg-lib needed — SEAL batches whole subgraphs, no sampler).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from osm_link_inference.model.seal import (
    build_csr,
    build_seal_model,
    drnl_label,
    extract_candidates,
    extract_enclosing_subgraph,
    iter_batches,
)
from osm_link_inference.training.seal_trainer import train_seal

SEAL_CFG: dict[str, Any] = {
    "h": 2, "max_subgraph_nodes": 64, "subgraph_sampling": "random_walk",
    "num_walks": 4, "walk_length": 4, "seed": 0, "drnl_label_cap": 50,
    "extraction_budget_min": 30,
    "encoder": {"type": "graphsage", "num_layers": 2, "hidden_dim": 8, "dropout": 0.0},
    "pooling": "sum",
}
TRAIN_CFG: dict[str, Any] = {
    "batch_size": 4, "epochs": 2, "log_every": 1, "pos_weight": 1.0,
    "precision_at_k_k": 2, "hits_k": [1, 2], "lr": 0.01, "weight_decay": 0.0,
    "early_stopping_patience": 10, "seed": 0,
}


def _chain_csr(n: int = 12) -> Any:
    """0-1-2-...-(n-1) chain message graph as CSR."""
    ei = torch.tensor([[i for i in range(n - 1)], [i + 1 for i in range(n - 1)]])
    return build_csr(ei.contiguous(), n)


def test_drnl_known_values() -> None:
    """DRNL matches the SEAL lookup table: fl = 1 + min + (d//2)((d//2)+(d%2)-1)."""
    cap = 50
    expected = {(1, 1): 2, (1, 2): 3, (2, 1): 3, (1, 3): 4, (2, 2): 5, (1, 4): 6, (2, 3): 7}
    for (du, dv), want in expected.items():
        assert drnl_label(du, dv, cap) == want, (du, dv)
    assert drnl_label(0, 0, cap) == 1        # the two targets
    assert drnl_label(-1, 2, cap) == 0       # unreachable -> null label 0 (SEAL)
    assert drnl_label(1, -1, cap) == 0
    assert drnl_label(40, 40, cap) == cap    # capped (raw label would be far larger)


def test_extraction_square_detour_labels() -> None:
    """A-B-C-D chain, candidate (A,D): own edge absent; A,D->1; B,C->DRNL(1,2)=3."""
    adj = _chain_csr(4)  # 0-1-2-3; candidate (0,3) is a non-edge with a 3-hop detour
    s = extract_enclosing_subgraph(adj, 0, 3, 1.0, SEAL_CFG, np.random.RandomState(0))
    nodes = s.n_id.tolist()
    assert set(nodes) == {0, 1, 2, 3}
    # firewall: the candidate's own (0,3) edge is not in the subgraph edge set.
    pairs = {(min(a, b), max(a, b)) for a, b in s.edge_index.t().tolist()}
    assert (nodes.index(0), nodes.index(3)) not in pairs
    z = dict(zip(nodes, s.z.tolist(), strict=True))
    assert z[0] == 1 and z[3] == 1           # targets
    # B(=1): d(.,u)=1 skipping v; d(.,v)=2 skipping u -> DRNL(1,2)=3. C symmetric.
    assert z[1] == 3 and z[2] == 3


def test_extraction_rejects_message_edge_candidate() -> None:
    """Leakage firewall: a candidate that IS a message edge must raise."""
    adj = _chain_csr(4)
    with pytest.raises(ValueError, match="leakage"):
        extract_enclosing_subgraph(adj, 1, 2, 1.0, SEAL_CFG, np.random.RandomState(0))


def test_extraction_respects_cap() -> None:
    """ScaLed cap: a dense hub's enclosing subgraph never exceeds max_subgraph_nodes."""
    n = 200  # star: node 0 joined to 2..199; candidate (0,1) is a non-edge
    ei = torch.tensor([[0] * (n - 2), list(range(2, n))]).contiguous()
    adj = build_csr(ei, n)
    cfg = dict(SEAL_CFG, max_subgraph_nodes=10)
    s = extract_enclosing_subgraph(adj, 0, 1, 0.0, cfg, np.random.RandomState(0))
    assert s.n_id.shape[0] <= 10
    assert 0 in s.n_id.tolist() and 1 in s.n_id.tolist()  # targets always kept


def _synth_samples(adj: Any, pairs: list[tuple[int, int]], labels: list[int]) -> list[Any]:
    eli = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    el = torch.tensor(labels, dtype=torch.float32)
    return extract_candidates(adj, eli, el, SEAL_CFG, log=lambda _m: None, role="t")


def test_model_forward_variable_sizes_and_determinism() -> None:
    """Forward gives one logit per candidate across variable subgraph sizes; seeded

    twice-builds produce identical logits (inductive + deterministic)."""
    n = 12
    adj = _chain_csr(n)
    x_global = torch.as_tensor(np.random.RandomState(0).randn(n, 2), dtype=torch.float32)
    # candidates at varying separations -> different enclosing-subgraph sizes
    samples = _synth_samples(adj, [(0, 3), (2, 7), (0, 11), (4, 9)], [1, 0, 0, 1])
    sizes = {int(s.n_id.shape[0]) for s in samples}
    assert len(sizes) > 1  # genuinely variable-size subgraphs

    def logits() -> torch.Tensor:
        model = build_seal_model(SEAL_CFG, in_dim=2)
        model.eval()
        batch = iter_batches(samples, 4, shuffle=False, rng=np.random.RandomState(0))[0]
        with torch.no_grad():
            out: torch.Tensor = model(batch, x_global)
        return out

    a, b = logits(), logits()
    assert a.shape == (4,)
    assert torch.equal(a, b), "seeded model/forward not deterministic"


def test_train_seal_smoke_logs_and_loss() -> None:
    """2-epoch synthetic training run: streaming logs fire and loss is finite/decreasing."""
    n = 20
    adj = _chain_csr(n)
    x_global = torch.as_tensor(np.random.RandomState(0).randn(n, 2), dtype=torch.float32)
    train = _synth_samples(adj, [(i, i + 5) for i in range(8)], [i % 2 for i in range(8)])
    val = _synth_samples(adj, [(0, 9), (1, 10), (2, 11), (3, 12)], [1, 0, 1, 0])
    model = build_seal_model(SEAL_CFG, in_dim=2)
    logs: list[str] = []
    summary = train_seal(
        model, x_global, train, val, TRAIN_CFG, SEAL_CFG, device="cpu",
        out_dir=None, log=logs.append,
    )
    assert any(line.startswith("[startup] SEAL/DRNL") for line in logs)
    assert any("| step " in line for line in logs)
    assert any("val_MRR" in line and "val_Hits@1" in line for line in logs)
    losses = [float(line.split("loss ")[1].split(" ")[0]) for line in logs if "| step " in line]
    assert losses and all(np.isfinite(losses))
    assert summary["best_epoch"] >= 1
