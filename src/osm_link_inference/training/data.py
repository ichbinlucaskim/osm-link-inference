"""PHASE 4 training data prep — role-separated candidates for train/val/test.

Lives in the `[ml]` path (torch/PyG). Builds, from the clean PHASE-2/3 artifacts:

- a `Data` holding `x` (node features) and `edge_index` = MESSAGE edges only (the
  encoder's connectivity — the leakage firewall, ADR-0010/0016/0020), and
- role-separated candidate sets (train / val / test), each with `edge_label_index`
  [2, N], `pair_features` [N, pair_dim] and the binary `edge_label`.

Candidate roles come from the split: a positive's role is its supervision edge's
split (val/test/train-supervision); a negative's role is its (spatially-confined)
endpoint role. The PHASE-3 `.npz` orders candidates as supervision positives (in
`supervision_edges` order) followed by negatives — the ordering this prep relies on
(documented invariant of `features.extract`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch_geometric.data import Data

from osm_link_inference.model.data import message_edge_index_from_split


@dataclass
class RoleCandidates:
    """Candidate node pairs for one split role."""

    edge_label_index: Tensor  # [2, N]
    pair_features: Tensor  # [N, pair_dim]
    edge_label: Tensor  # [N] 1=positive, 0=negative

    def __len__(self) -> int:
        return int(self.edge_label.shape[0])

    @property
    def n_pos(self) -> int:
        return int((self.edge_label == 1).sum())


@dataclass
class TrainingData:
    """Shared message graph + role-separated candidates."""

    data: Data  # x, edge_index (message edges)
    train: RoleCandidates
    val: RoleCandidates
    test: RoleCandidates
    node_ids: list[Any]  # graph node order -> OSM id (to label predictions)
    in_dim: int
    pair_dim: int


def _role_of_node(emap: dict[Any, dict[str, Any]], splits: dict[str, list[Any]]) -> dict[Any, str]:
    role_of: dict[Any, str] = {}
    for role in ("train", "val", "test"):
        for eid in splits[role]:
            e = emap[eid]
            role_of[e["u"]] = role
            role_of[e["v"]] = role
    return role_of


def load_training_data(
    graph_payload: dict[str, Any], split_payload: dict[str, Any], npz: Any
) -> TrainingData:
    """Assemble role-separated candidates + the message graph from clean artifacts."""
    node_ids = [n["id"] for n in graph_payload["nodes"]]
    emap = {e["id"]: e for e in graph_payload["edges"]}
    splits = split_payload["splits"]

    x = torch.as_tensor(npz["node_features"], dtype=torch.float32)
    mei = message_edge_index_from_split(graph_payload, split_payload)
    # .contiguous(): pyg-lib's neighbor sampler requires contiguous edge tensors.
    edge_index = torch.as_tensor(mei, dtype=torch.long).contiguous()
    data = Data(x=x, edge_index=edge_index, num_nodes=len(node_ids))

    pair_index = npz["pair_index"]
    pair_features = npz["pair_features"]
    pair_label = npz["pair_label"]

    # Reconstruct per-candidate role (npz order: supervision positives, then negatives).
    val_set, test_set = set(splits["val"]), set(splits["test"])
    role_of = _role_of_node(emap, splits)
    roles: list[str] = []
    for eid in split_payload["supervision_edges"]:
        roles.append("val" if eid in val_set else "test" if eid in test_set else "train")
    for neg in split_payload["negatives"]:
        roles.append(role_of.get(neg["u"], "train"))
    role_arr = np.array(roles)
    if len(role_arr) != len(pair_index):
        raise ValueError(f"role/candidate mismatch: {len(role_arr)} vs {len(pair_index)}")

    def pack(mask: NDArray[Any]) -> RoleCandidates:
        return RoleCandidates(
            edge_label_index=torch.as_tensor(pair_index[mask].T, dtype=torch.long).contiguous(),
            pair_features=torch.as_tensor(pair_features[mask], dtype=torch.float32),
            edge_label=torch.as_tensor(pair_label[mask], dtype=torch.float32),
        )

    return TrainingData(
        data=data,
        train=pack(role_arr == "train"),
        val=pack(role_arr == "val"),
        test=pack(role_arr == "test"),
        node_ids=node_ids,
        in_dim=int(x.shape[1]),
        pair_dim=int(pair_features.shape[1]),
    )
