"""PHASE 4 — PHASE-3 features -> PyG `Data` conversion (ADR-0007/0018/0019).

Lives in the `[ml]` extra path: this module MAY import torch/PyG. The deterministic
core (data/split/features/topology) stays torch-free.

Builds a `torch_geometric.data.Data` where (the model-level leakage firewall,
ADR-0010/0016/0018):

- ``x``                = node features (degree, betweenness) — PHASE 3.
- ``edge_index``       = MESSAGE edges only, as node-index COO [2, E_message]. This
  is the only connectivity the encoder ever message-passes over.
- ``edge_attr``        = edge features (highway one-hot + length + observed attrs),
  aligned 1:1 to ``edge_index`` (same message-edge order PHASE 3 used).
- ``edge_label_index`` = candidate pairs [2, N] (supervision positives + PHASE-2c
  negatives) — the prediction TARGETS, never in ``edge_index``.
- ``edge_label``       = 1 (positive) / 0 (negative) per candidate.
- ``pair_features``    = PHASE-3 pair features (CN/AA/distance) [N, 3], aligned to
  ``edge_label_index``, for the HadamardMLP decoder (ADR-0018).

`build_pyg_data` ASSERTS no candidate pair appears in ``edge_index`` — the model-level
analogue of the PHASE 2/3 firewalls. The `.pt` is a derived, gitignored cache; JSON /
`.npz` remain the source of truth (ADR-0007). Loading it later needs
`weights_only=False` (it holds a PyG `Data`), which is safe for our own trusted cache.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch_geometric.data import Data

Arr = NDArray[Any]


def build_pyg_data(
    node_features: Arr,
    edge_features: Arr,
    message_edge_index: Arr,
    pair_index: Arr,
    pair_label: Arr,
    pair_features: Arr,
) -> Data:
    """Assemble a leakage-safe PyG `Data` from PHASE-3 arrays.

    message_edge_index / pair_index are node-index COO ([2, E]) / [N, 2] arrays.
    Asserts the firewall: no candidate pair (unordered) is a message edge.
    """
    n_nodes = node_features.shape[0]
    if message_edge_index.shape[0] != 2:
        raise ValueError(f"message_edge_index must be [2, E]; got {message_edge_index.shape}")
    if pair_index.shape[1] != 2:
        raise ValueError(f"pair_index must be [N, 2]; got {pair_index.shape}")

    # Firewall (ADR-0016/0018): candidate edges must NOT be in the message graph.
    message_pairs = {
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in zip(message_edge_index[0], message_edge_index[1], strict=True)
    }
    for u, v in pair_index:
        pair = (min(int(u), int(v)), max(int(u), int(v)))
        if pair in message_pairs:
            raise ValueError(
                f"leakage: candidate pair {pair} is a message edge — it would be visible "
                "to the encoder (ADR-0016/0018 firewall violated)"
            )

    data = Data(
        x=torch.as_tensor(node_features, dtype=torch.float32),
        # .contiguous(): pyg-lib's neighbor sampler requires contiguous edge tensors.
        edge_index=torch.as_tensor(message_edge_index, dtype=torch.long).contiguous(),
        edge_attr=torch.as_tensor(edge_features, dtype=torch.float32),
        edge_label_index=torch.as_tensor(pair_index.T, dtype=torch.long).contiguous(),
        edge_label=torch.as_tensor(pair_label, dtype=torch.float32),
        num_nodes=n_nodes,
    )
    data.pair_features = torch.as_tensor(pair_features, dtype=torch.float32)
    _validate_shapes(data)
    return data


def _validate_shapes(data: Data) -> None:
    """Cross-check the assembled tensors line up (fail fast on misalignment)."""
    n_msg = data.edge_index.shape[1]
    if data.edge_attr.shape[0] != n_msg:
        raise ValueError(f"edge_attr rows {data.edge_attr.shape[0]} != edge_index cols {n_msg}")
    n_cand = data.edge_label_index.shape[1]
    if data.edge_label.shape[0] != n_cand:
        raise ValueError(f"edge_label {data.edge_label.shape[0]} != candidates {n_cand}")
    if data.pair_features.shape[0] != n_cand:
        raise ValueError(f"pair_features {data.pair_features.shape[0]} != candidates {n_cand}")


def message_edge_index_from_split(
    graph_payload: dict[str, Any], split_payload: dict[str, Any]
) -> Arr:
    """Map the split's message edges to a node-index COO [2, E_message].

    Uses the same node ordering (graph node order) and message-edge ordering
    (``split['message_edges']``) that PHASE 3 used, so edge_features align 1:1.
    """
    node_ids = [n["id"] for n in graph_payload["nodes"]]
    index_of = {nid: i for i, nid in enumerate(node_ids)}
    emap = {e["id"]: e for e in graph_payload["edges"]}
    src, dst = [], []
    for eid in split_payload["message_edges"]:
        e = emap[eid]
        src.append(index_of[e["u"]])
        dst.append(index_of[e["v"]])
    return np.array([src, dst], dtype=np.int64)


def pyg_data_from_artifacts(
    graph_payload: dict[str, Any], split_payload: dict[str, Any], npz: Any
) -> Data:
    """Build `Data` from the saved PHASE-3 `.npz` + graph/split JSON (no re-extraction)."""
    return build_pyg_data(
        node_features=npz["node_features"],
        edge_features=npz["edge_features"],
        message_edge_index=message_edge_index_from_split(graph_payload, split_payload),
        pair_index=npz["pair_index"],
        pair_label=npz["pair_label"],
        pair_features=npz["pair_features"],
    )
