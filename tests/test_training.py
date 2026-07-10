"""PHASE 4 training tests (tiny synthetic only — NO full-data training).

Proves plumbing: loss decreases, the training-time leakage firewall (message passing
never includes a candidate edge), seeded reproducibility, and that emitted predictions
validate against prediction.schema. Requires the [ml] extra + pyg-lib.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("pyg_lib", reason="LinkNeighborLoader neighbor sampling needs pyg-lib")

from torch_geometric.data import Data  # noqa: E402

from osm_link_inference.contracts import validate  # noqa: E402
from osm_link_inference.model.gnn import build_model  # noqa: E402
from osm_link_inference.training import (  # noqa: E402
    RoleCandidates,
    TrainingData,
    predict,
    train,
)
from osm_link_inference.training.trainer import _make_loader  # noqa: E402

PAIR_DIM = 3
_CFG = {
    "num_neighbors": [5, 5], "batch_size": 4, "epochs": 3, "log_every": 1,
    "loss": "bce_with_logits", "pos_weight": 1.0, "precision_at_k_k": 2,
    "optimizer": "adam", "lr": 0.01, "weight_decay": 0.0,
    "early_stopping_patience": 10, "lr_schedule": "none", "seed": 0,
}
_MODEL_CFG = {
    "encoder": {"type": "graphsage", "num_layers": 2, "hidden_dim": 16, "out_dim": 8,
                "aggregation": "mean", "dropout": 0.0},
    "decoder": {"type": "hadamard_mlp", "hidden_dims": [16], "dropout": 0.0},
    "structural_source": "message_graph", "seed": 0,
}


def _synth_td() -> TrainingData:
    """40-node chain message graph; candidates are |u-v|>=10 pairs (never message edges)."""
    n = 40
    rng = np.random.RandomState(0)
    x = torch.as_tensor(rng.randn(n, 2), dtype=torch.float32)
    chain = np.array([[i, i + 1] for i in range(n - 1)]).T  # message edges (|u-v|=1)
    ei = torch.as_tensor(chain, dtype=torch.long).contiguous()
    data = Data(x=x, edge_index=ei, num_nodes=n)

    def cands(pairs: list[tuple[int, int]], labels: list[int]) -> RoleCandidates:
        idx = torch.tensor(pairs, dtype=torch.long).T.contiguous()
        return RoleCandidates(
            edge_label_index=idx,
            pair_features=torch.as_tensor(rng.randn(len(pairs), PAIR_DIM), dtype=torch.float32),
            edge_label=torch.tensor(labels, dtype=torch.float32),
        )

    train_c = cands([(i, i + 10) for i in range(12)], [i % 2 for i in range(12)])
    val_c = cands([(0, 20), (1, 21), (2, 22), (3, 23)], [1, 0, 1, 0])
    test_c = cands([(0, 30), (1, 31), (2, 32)], [1, 0, 1])
    return TrainingData(data, train_c, val_c, test_c, list(range(n)), in_dim=2, pair_dim=PAIR_DIM)


def _run(logs: list[str]) -> None:
    td = _synth_td()
    model = build_model(_MODEL_CFG, in_dim=2, pair_dim=PAIR_DIM)
    train(td, model, _CFG, device="cpu", out_dir=None, log=logs.append)


def _step_losses(logs: list[str]) -> list[float]:
    return [float(line.split("loss ")[1].split(" ")[0]) for line in logs if "| step " in line]


def test_loss_decreases() -> None:
    """Plumbing: training loss trends down over a few steps."""
    logs: list[str] = []
    _run(logs)
    losses = _step_losses(logs)
    assert len(losses) >= 3
    assert min(losses) < losses[0], f"loss did not improve: {losses[:5]}..."


def test_training_firewall_message_only() -> None:
    """Firewall: no candidate seed edge appears in a batch's message edge_index."""
    td = _synth_td()
    loader = _make_loader(td.data, td.train, _CFG, shuffle=False)
    for batch in loader:
        msg = {(min(u, v), max(u, v)) for u, v in batch.edge_index.t().tolist()}
        seeds = {(min(u, v), max(u, v)) for u, v in batch.edge_label_index.t().tolist()}
        assert seeds.isdisjoint(msg), "candidate edge leaked into message passing"


def test_reproducible() -> None:
    """Seeded twice-run produces identical step losses."""
    a: list[str] = []
    b: list[str] = []
    _run(a)
    _run(b)
    assert _step_losses(a) == _step_losses(b)


def test_startup_and_epoch_logs_present() -> None:
    """Streaming logs include the startup, per-step, and per-epoch summary lines."""
    logs: list[str] = []
    _run(logs)
    assert any(line.startswith("[startup]") for line in logs)
    assert any("| step " in line for line in logs)
    assert any("val_AUC" in line and "val_AP" in line for line in logs)


def test_per_city_checkpoint_names_do_not_overwrite() -> None:
    """Per-city checkpoint names (ADR-0026): two cities write two distinct files."""
    td = _synth_td()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        for name in ("checkpoint_calgary.pt", "checkpoint_edmonton.pt"):
            model = build_model(_MODEL_CFG, in_dim=2, pair_dim=PAIR_DIM)
            train(td, model, _CFG, device="cpu", out_dir=out, checkpoint_name=name,
                  log=lambda _m: None)
        saved = sorted(p.name for p in out.glob("checkpoint_*.pt"))
    assert saved == ["checkpoint_calgary.pt", "checkpoint_edmonton.pt"], saved


def test_predictions_validate_against_schema() -> None:
    """Emitted test predictions form a prediction.schema-valid payload (ADR-0019)."""
    td = _synth_td()
    model = build_model(_MODEL_CFG, in_dim=2, pair_dim=PAIR_DIM)
    train(td, model, _CFG, device="cpu", out_dir=None, log=lambda _m: None)
    preds = predict(td, model, _CFG, device="cpu")
    payload = {
        "schema_version": "1.0.0", "region": "synthetic", "model_id": "sage_hadamard_v1",
        "edge_candidates": preds, "attribute": None,
    }
    validate(payload, "prediction")
    assert len(preds) == len(td.test)
    assert all(0.0 <= p["prob"] <= 1.0 for p in preds)
