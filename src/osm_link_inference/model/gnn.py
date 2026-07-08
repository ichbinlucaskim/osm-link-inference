"""PHASE 4 — link-prediction model: SAGE encoder + HadamardMLP decoder (ADR-0018).

v1 = the hand-crafted-pairwise baseline in the NCN direction: a 2-layer inductive
GraphSAGE encoder over the MESSAGE GRAPH ONLY, and a HadamardMLP decoder that takes
`h_u ⊙ h_v` concatenated with the PHASE-3 pair features (CN/AA/distance) → MLP → logit.

Model definition only — NO training loop / optimizer / epochs (next step). Lives in
the `[ml]` extra path (imports torch/PyG); the deterministic core stays torch-free.

Leakage firewall (ADR-0016/0018): `forward` message-passes over `edge_index` only —
the caller passes MESSAGE edges — and reads candidate pairs from `edge_label_index`;
candidates never enter message passing. `edge_index` is symmetrized (`to_undirected`)
so a road segment aggregates in both directions.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected


class SAGEEncoder(nn.Module):
    """Inductive 2-layer (configurable) GraphSAGE encoder (ADR-0018)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1; got {num_layers}")
        self.dropout = dropout
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            # SAGEConv keeps a separate root weight (x_i' = W1 x_i + W2 mean_j x_j).
            self.convs.append(SAGEConv(dims[i], dims[i + 1], aggr=aggr))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Node embeddings from message passing over `edge_index` (message edges)."""
        edge_index = to_undirected(edge_index, num_nodes=x.size(0))
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class HadamardMLPDecoder(nn.Module):
    """HadamardMLP over [h_u ⊙ h_v ‖ pair_features] → single logit (ADR-0018)."""

    def __init__(
        self, emb_dim: int, pair_dim: int, hidden_dims: list[int], dropout: float = 0.5
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = emb_dim + pair_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, h_u: Tensor, h_v: Tensor, pair_features: Tensor) -> Tensor:
        """Per-candidate logit [N] from the Hadamard product + PHASE-3 pair features."""
        z = torch.cat([h_u * h_v, pair_features], dim=-1)
        return cast(Tensor, self.mlp(z).squeeze(-1))


class LinkPredictor(nn.Module):
    """Encoder + decoder for link prediction (ADR-0018). Definition only, no training."""

    def __init__(self, encoder: SAGEEncoder, decoder: HadamardMLPDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_label_index: Tensor, pair_features: Tensor
    ) -> Tensor:
        """Per-candidate logits [N].

        x, edge_index: node features + MESSAGE edges (encoder input).
        edge_label_index [2, N]: candidate pairs (targets — never in edge_index).
        pair_features [N, pair_dim]: PHASE-3 pair features aligned to candidates.
        """
        z = self.encoder(x, edge_index)
        h_u = z[edge_label_index[0]]
        h_v = z[edge_label_index[1]]
        return cast(Tensor, self.decoder(h_u, h_v, pair_features))


def _seeded_xavier_init(module: nn.Module, seed: int) -> None:
    """Deterministic Xavier init of all Linear/SAGEConv weights (ADR-0019)."""
    torch.manual_seed(seed)
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, SAGEConv):
            m.reset_parameters()


def build_model(config: dict[str, Any], in_dim: int, pair_dim: int) -> LinkPredictor:
    """Construct the LinkPredictor from conf/model.yaml (ADR-0018/0019), seeded."""
    enc_cfg = config["encoder"]
    dec_cfg = config["decoder"]
    seed = int(config["seed"])
    torch.manual_seed(seed)  # governs layer construction RNG
    encoder = SAGEEncoder(
        in_dim=in_dim,
        hidden_dim=int(enc_cfg["hidden_dim"]),
        out_dim=int(enc_cfg["out_dim"]),
        num_layers=int(enc_cfg["num_layers"]),
        dropout=float(enc_cfg["dropout"]),
        aggr=str(enc_cfg["aggregation"]),
    )
    decoder = HadamardMLPDecoder(
        emb_dim=int(enc_cfg["out_dim"]),
        pair_dim=pair_dim,
        hidden_dims=[int(h) for h in dec_cfg["hidden_dims"]],
        dropout=float(dec_cfg["dropout"]),
    )
    model = LinkPredictor(encoder, decoder)
    _seeded_xavier_init(model, seed)
    return model
