"""SEAL/DRNL proposed method (ADR-0024) with scale-safe extraction (ADR-0025).

Lives in the `[ml]` path (torch/PyG). Three pieces:

1. **Enclosing-subgraph extraction** — per candidate (u, v), the h-hop enclosing
   subgraph {i | d(i,u) <= h or d(i,v) <= h} on the MESSAGE GRAPH ONLY (the leakage
   firewall, ADR-0010/0020/0023: the candidate's own edge is never a message edge —
   asserted here per candidate). Implemented as bounded local BFS over a CSR adjacency
   built ONCE: O(subgraph) per candidate. PyG's `k_hop_subgraph` (verified against
   installed 2.6.1) was rejected for this loop — it masks the full edge_index per call,
   i.e. O(E) per candidate x ~10^5 candidates = the exact blow-up ADR-0025 forbids.
   ScaLed-style cost cap: if the h-hop ball exceeds `max_subgraph_nodes`, sample it via
   seeded random walks from the two targets (arXiv 2206.12004, verified).

2. **DRNL labeling** — exactly the verified SEAL formula (arXiv 1802.09691):
   ``fl(i) = 1 + min(d_u, d_v) + (d//2) * ((d//2) + (d % 2) - 1)`` with d = d_u + d_v;
   the two targets get label 1; unreachable (either distance infinite) gets 0; and
   d(i,u) is computed with v temporarily removed (and vice versa) — the "pure distance".
   Labels are capped at `drnl_label_cap`, one-hot encoded, and concatenated to the
   global node features.

3. **Subgraph GNN** — SAGEConv stack over the labeled subgraph, `global_add_pool`
   (sum readout, conf/seal.yaml `pooling: sum` — DGCNN SortPooling deferred), linear
   head to one link logit. Same BCE/metrics machinery as the SAGE path (comparable).

Extraction happens ONCE per run (deterministic given the seed) and is reused across
epochs (ADR-0025 "reuse where possible"); throughput is logged and a fail-fast budget
guard aborts a projected-too-slow run instead of grinding (the wedged-run lesson).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import SAGEConv, global_add_pool

Arr = NDArray[Any]
Logger = Callable[[str], None]

_UNREACHABLE = -1  # BFS marker; DRNL maps it to the null label 0


# ------------------------------------------------------------------ CSR adjacency
@dataclass
class CSRAdjacency:
    """Compact undirected adjacency (built once) for O(subgraph) local BFS."""

    indptr: Arr  # [n_nodes + 1]
    indices: Arr  # [2 * n_edges]

    def neighbors(self, i: int) -> Arr:
        return self.indices[self.indptr[i] : self.indptr[i + 1]]

    def has_edge(self, u: int, v: int) -> bool:
        return bool(np.isin(v, self.neighbors(u)).any())


def build_csr(edge_index: Tensor, num_nodes: int) -> CSRAdjacency:
    """Symmetrized CSR from a [2, E] message edge_index (both directions)."""
    src = np.concatenate([edge_index[0].numpy(), edge_index[1].numpy()])
    dst = np.concatenate([edge_index[1].numpy(), edge_index[0].numpy()])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    np.cumsum(indptr, out=indptr)
    return CSRAdjacency(indptr=indptr, indices=dst.astype(np.int64))


# ------------------------------------------------------------------ DRNL
def drnl_label(d_u: int, d_v: int, cap: int) -> int:
    """Verified DRNL (SEAL, arXiv 1802.09691): targets -> 1, unreachable -> 0, capped."""
    if d_u == 0 and d_v == 0:  # a target node
        return 1
    if d_u == _UNREACHABLE or d_v == _UNREACHABLE:
        return 0
    d = d_u + d_v
    label = 1 + min(d_u, d_v) + (d // 2) * ((d // 2) + (d % 2) - 1)
    return min(label, cap)


def _bfs_distances(
    adj: CSRAdjacency, source: int, allowed: dict[int, int], skip: int
) -> dict[int, int]:
    """BFS distances from `source` within the `allowed` node set, skipping `skip`.

    `skip` is the OTHER target, temporarily removed per the SEAL DRNL definition
    ("when calculating d(i,x), we temporally remove y", verified).
    """
    dist = {source: 0}
    frontier = [source]
    while frontier:
        nxt: list[int] = []
        for a in frontier:
            for b in adj.neighbors(a):
                ib = int(b)
                if ib == skip or ib not in allowed or ib in dist:
                    continue
                dist[ib] = dist[a] + 1
                nxt.append(ib)
        frontier = nxt
    return dist


# ------------------------------------------------------------------ extraction
@dataclass
class SubgraphSample:
    """One candidate's DRNL-labeled enclosing subgraph (local node indexing)."""

    n_id: Tensor  # [n] global node indices (for global-feature lookup)
    edge_index: Tensor  # [2, m] local, both directions
    z: Tensor  # [n] capped DRNL labels
    label: float  # 1 = positive, 0 = negative


def _hop_ball(adj: CSRAdjacency, u: int, v: int, h: int) -> list[int]:
    """Nodes within h hops of u or v (the enclosing-subgraph node set), BFS order."""
    seen = {u: 0, v: 0}
    order = [u, v]
    frontier = [u, v]
    for _ in range(h):
        nxt: list[int] = []
        for a in frontier:
            for b in adj.neighbors(a):
                ib = int(b)
                if ib not in seen:
                    seen[ib] = 0
                    order.append(ib)
                    nxt.append(ib)
        frontier = nxt
    return order


def _walk_sample(
    adj: CSRAdjacency, u: int, v: int, cap: int, num_walks: int, walk_length: int,
    rng: np.random.RandomState,
) -> list[int]:
    """ScaLed-style: cap the subgraph via seeded random walks from the two targets."""
    visited = {u: 0, v: 0}
    order = [u, v]
    for start in (u, v):
        for _ in range(num_walks):
            cur = start
            for _ in range(walk_length):
                nbrs = adj.neighbors(cur)
                if len(nbrs) == 0:
                    break
                cur = int(nbrs[rng.randint(len(nbrs))])
                if cur not in visited:
                    visited[cur] = 0
                    order.append(cur)
            if len(order) >= cap:
                return order[:cap]
    return order[:cap]


def extract_enclosing_subgraph(
    adj: CSRAdjacency, u: int, v: int, label: float, config: dict[str, Any],
    rng: np.random.RandomState,
) -> SubgraphSample:
    """h-hop enclosing subgraph + DRNL labels for one candidate (ADR-0024/0025).

    Asserts the leakage firewall: the candidate's own (u, v) edge must be absent from
    the message graph (ADR-0010/0020/0023) — and therefore from the subgraph.
    """
    if adj.has_edge(u, v):
        raise ValueError(
            f"leakage: candidate ({u},{v}) is a message edge — its enclosing subgraph "
            "would contain its own answer (ADR-0020/0023 firewall violated)"
        )
    h = int(config["h"])
    cap = int(config["max_subgraph_nodes"])
    nodes = _hop_ball(adj, u, v, h)
    if len(nodes) > cap:
        if str(config["subgraph_sampling"]) == "random_walk":
            nodes = _walk_sample(
                adj, u, v, cap, int(config["num_walks"]), int(config["walk_length"]), rng
            )
        else:  # "full" keeps the ball only when it fits; otherwise hard-truncate
            nodes = nodes[:cap]

    local = {g: i for i, g in enumerate(nodes)}
    src: list[int] = []
    dst: list[int] = []
    for g, i in local.items():
        for b in adj.neighbors(g):
            j = local.get(int(b))
            if j is not None:
                src.append(i)
                dst.append(j)  # CSR is symmetric, so both directions arrive naturally

    # DRNL within the (sampled) subgraph, each distance skipping the other target.
    du = _bfs_distances(adj, u, local, skip=v)
    dv = _bfs_distances(adj, v, local, skip=u)
    label_cap = int(config["drnl_label_cap"])
    z = [
        1 if g in (u, v) else drnl_label(du.get(g, _UNREACHABLE), dv.get(g, _UNREACHABLE),
                                         label_cap)
        for g in nodes
    ]

    edge_index = (
        torch.tensor([src, dst], dtype=torch.long)
        if src else torch.zeros((2, 0), dtype=torch.long)
    )
    return SubgraphSample(
        n_id=torch.tensor(nodes, dtype=torch.long),
        edge_index=edge_index.contiguous(),
        z=torch.tensor(z, dtype=torch.long),
        label=float(label),
    )


def extract_candidates(
    adj: CSRAdjacency,
    edge_label_index: Tensor,
    edge_label: Tensor,
    config: dict[str, Any],
    *,
    log: Logger,
    role: str,
) -> list[SubgraphSample]:
    """Extract all of a role's subgraphs ONCE (reused across epochs, ADR-0025).

    Logs throughput every `_LOG_BLOCK` candidates so a slow extraction is visible, and
    fail-fast aborts if the projected total exceeds `extraction_budget_min` — cap
    harder / sample more instead of grinding (the wedged-run lesson).
    """
    rng = np.random.RandomState(int(config["seed"]))
    budget_s = float(config["extraction_budget_min"]) * 60.0
    n = edge_label_index.shape[1]
    out: list[SubgraphSample] = []
    t0 = time.perf_counter()
    block = 1000
    for i in range(n):
        out.append(
            extract_enclosing_subgraph(
                adj, int(edge_label_index[0, i]), int(edge_label_index[1, i]),
                float(edge_label[i]), config, rng,
            )
        )
        done = i + 1
        if done % block == 0 or done == n:
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-9)
            projected = n / max(rate, 1e-9)
            log(
                f"[extract:{role}] {done:,}/{n:,} subgraphs | {rate:,.0f} cand/s "
                f"| elapsed {elapsed:.1f}s | projected total {projected:.1f}s"
            )
            if projected > budget_s:
                raise RuntimeError(
                    f"[guard] projected {role} extraction {projected:.0f}s exceeds the "
                    f"{budget_s:.0f}s budget (conf/seal.yaml extraction_budget_min) — "
                    "lower max_subgraph_nodes / num_walks / walk_length; do not grind "
                    "(ADR-0025)."
                )
    return out


# ------------------------------------------------------------------ subgraph GNN
class SEALModel(nn.Module):
    """SAGEConv stack over the DRNL-labeled enclosing subgraph -> sum pool -> logit.

    Input per node: one_hot(capped DRNL label) ++ global node features (ADR-0024). Sum
    readout per conf/seal.yaml `pooling: sum` (order-invariant, size-aware — subgraph
    size itself is signal; SortPooling deferred there).
    """

    def __init__(
        self, in_dim: int, label_cap: int, hidden_dim: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.label_cap = label_cap
        self.dropout = dropout
        self.convs = nn.ModuleList()
        prev = label_cap + 1 + in_dim  # one-hot labels (0..cap) ++ node features
        for _ in range(num_layers):
            self.convs.append(SAGEConv(prev, hidden_dim, aggr="mean"))
            prev = hidden_dim
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, batch: Batch, x_global: Tensor) -> Tensor:
        """Per-candidate logits [B] from a Batch of labeled subgraphs."""
        z_onehot = F.one_hot(batch.z, self.label_cap + 1).float()
        x = torch.cat([z_onehot, x_global[batch.n_id]], dim=1)
        for conv in self.convs:
            x = conv(x, batch.edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = global_add_pool(x, batch.batch)
        out: Tensor = self.head(pooled).squeeze(-1)
        return out


def build_seal_model(config: dict[str, Any], in_dim: int) -> SEALModel:
    """Construct the SEAL subgraph GNN from conf/seal.yaml (seeded init)."""
    enc = config["encoder"]
    torch.manual_seed(int(config["seed"]))
    return SEALModel(
        in_dim=in_dim,
        label_cap=int(config["drnl_label_cap"]),
        hidden_dim=int(enc["hidden_dim"]),
        num_layers=int(enc["num_layers"]),
        dropout=float(enc["dropout"]),
    )


# ------------------------------------------------------------------ batching / scoring
def _to_data(s: SubgraphSample) -> Data:
    return Data(
        z=s.z, n_id=s.n_id, edge_index=s.edge_index, y=torch.tensor([s.label]),
        num_nodes=int(s.n_id.shape[0]),
    )


def iter_batches(
    samples: Sequence[SubgraphSample], batch_size: int, *, shuffle: bool,
    rng: np.random.RandomState,
) -> list[Batch]:
    """Deterministic (seeded) mini-batches of subgraphs via Batch.from_data_list."""
    order = rng.permutation(len(samples)) if shuffle else np.arange(len(samples))
    return [
        Batch.from_data_list([_to_data(samples[int(j)]) for j in order[i : i + batch_size]])
        for i in range(0, len(order), batch_size)
    ]


@torch.no_grad()
def seal_scores(
    model: SEALModel, samples: Sequence[SubgraphSample], x_global: Tensor,
    batch_size: int, device: str,
) -> tuple[Arr, Arr]:
    """(sigmoid scores, labels) over `samples`, in sample order (for eval/predict)."""
    model.eval()
    rng = np.random.RandomState(0)  # unused (shuffle=False); keeps one code path
    scores: list[Arr] = []
    labels: list[Arr] = []
    for batch in iter_batches(samples, batch_size, shuffle=False, rng=rng):
        batch = batch.to(device)
        logits = model(batch, x_global)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch.y.cpu().numpy())
    return np.concatenate(scores), np.concatenate(labels)
