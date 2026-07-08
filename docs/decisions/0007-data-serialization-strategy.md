# ADR 0007 — Data serialization strategy (JSON contract layer vs PyG `.pt` cache)

- Status: Accepted
- Date: 2026-06-30

## Resolution — torch upgrade (2026-07-08)

The parked `torch>=2.6` upgrade (the pre-PHASE-4 prerequisite for CVE-2025-32434)
is **resolved**. Adopted in the `[ml]` extra, verified against official sources +
empirically on this platform (Python 3.11 / macOS arm64):

- **`torch==2.6.0`** — 2.6.0 is the patched version for **CVE-2025-32434**
  (`torch.load` RCE even with `weights_only=True`; affects `<=2.5.1`, CVSS 9.3,
  GHSA-53q9-r3pm-6pq6) and the release that flips the `weights_only` secure
  default. cp311/macOS-arm64 wheel confirmed on PyPI.
- **`torch-geometric==2.6.1`** — the matched PyG release; PyG's core package does
  not hard-pin torch (`requires_python>=3.8`), so it is compatible with torch 2.6;
  cp311 wheel confirmed. PyG publishes binaries for torch 2.6/2.7/2.8.
- **`weights_only` — empirically verified.** In 2.6.0 the `torch.load` *signature*
  default is the sentinel `weights_only=None`, which resolves to **True** at
  runtime: a default `torch.load` of an arbitrary-class pickle is **rejected**
  (`UnpicklingError: Weights only load failed`), while explicit `weights_only=False`
  remains the opt-in escape hatch. This is the security property this ADR relies on
  when we begin emitting/loading `.pt` caches at PHASE 4.
- **PHASE-4 note (not a change now):** basic `Data(x, edge_index, edge_attr)`
  construction is unchanged from PyG 2.5.3; the compiled extras
  (`torch-scatter`/`torch-sparse`) are optional (`pyg-lib`) and not needed for
  `Data`. A full PyG 2.5→2.6 changelog review is a PHASE-4 implementation-time check.

The environment is now on secure torch≥2.6. `.pt` emission (converting the PHASE-3
`.npz` caches to PyG `Data` `.pt`) remains deferred to PHASE 4 per the Decision below.

## Context

This decision governs how data is serialized across every phase (2→14), so it is
load-bearing.

- PHASE 1 output conforms to `graph.schema` (JSON Schema draft 2020-12) and is
  validated by `contracts.validate`. **JSON Schema validates JSON only** — the
  contract layer is therefore inherently JSON.
- City graphs are large (measured drivable graphs, snapshot 2026-06-29): Calgary
  242,615 nodes / 264,357 edges; Edmonton 188,804 / 203,793. They serialize today
  as compact single-line JSON — correct for a machine-to-machine intermediate
  artifact, not meant to be human-read.
- Downstream (PHASE 3 features → PHASE 4 model) needs PyG `Data` objects. Per the
  PyG docs, a `Data` object holds `x` (node features, `[num_nodes,
  num_node_features]`), `edge_index` (graph connectivity in **COO format, shape
  `[2, num_edges]`**), and `edge_attr` (`[num_edges, num_edge_features]`).
- `.pt` files (`torch.save` / pickle) have two properties that drive this ADR,
  both verified against primary sources:
  - **Version-sensitivity.** `torch.load` uses an unpickler; with the safe path
    enabled it is restricted to "tensors, primitive types, dictionaries and any
    types added via `torch.serialization.add_safe_globals()`". A `.pt` holding
    framework objects (like a PyG `Data`) is thus tied to the classes/versions
    present at load time.
  - **Security / pickle risk.** The `torch.load` docs state plainly: *"Never load
    data from an untrusted source."* In **PyTorch 2.6** the default of
    `weights_only` was flipped from `False` to `True` (deprecation began in 2.4)
    as a security hardening. Separately, **CVE-2025-32434** (GHSA-53q9-r3pm-6pq6,
    CVSS 9.3) showed RCE was achievable *even with* `weights_only=True` on a
    crafted legacy `.tar` model, for all PyTorch **< 2.6.0**; it was patched in
    **2.6.0**.

Our `[ml]` extra currently pins `torch==2.3.1` and `torch-geometric==2.5.3`.
`torch 2.3.1` is **below 2.6.0**, so it (a) predates the safe `weights_only=True`
default and (b) is in the CVE-2025-32434-affected range. This must be addressed
before any `.pt` code is written (see Decision).

## Decision

1. **JSON is the source of truth / contract layer.** Every inter-module payload
   that crosses a schema boundary (graph, split, features-manifest, prediction,
   proposal, quality_report) is JSON, validated against its schema. Compact (no
   indent) is the default for large machine-consumed artifacts; pretty-print only
   small human-facing ones.

2. **PyG `.pt` is a derived training cache, never a source of truth.** PHASE 3/4
   convert validated JSON → PyG `Data` and cache as `.pt` for fast model loading.
   `.pt` files are gitignored, never committed, never redistributed, and always
   regenerable from the JSON source.

3. **Loading discipline.** `.pt` is only ever loaded from our own freshly
   generated local cache — never from an untrusted/downloaded source. On
   `torch >= 2.6` the `weights_only=True` default applies; loading a PyG `Data`
   under it requires registering PyG's classes via
   `torch.serialization.add_safe_globals(...)` (the principled path). Because the
   cache is exclusively our own local file, `weights_only=False` is a *contained*
   fallback, but the registration path is preferred. (The exact set of PyG
   globals / whether PyG auto-registers them is an implementation-time detail to
   confirm against the pinned PyG version.)

4. **Pin a safe ML stack (prerequisite, not done in this ADR).** Before any `.pt`
   code lands, bump the `[ml]` extra to **`torch>=2.6.0`** (justification:
   CVE-2025-32434 patch *and* the secure `weights_only=True` default both arrive
   in 2.6.0) and **`torch-geometric>=2.6.0`** (PyG publishes binaries for torch
   2.6/2.7/2.8; 2.6 is the first PyG line aligned with the patched torch). The
   current `torch==2.3.1` / `torch-geometric==2.5.3` pins are unsafe for `.pt`
   loading and must not be used to read `.pt`. **This ADR does not edit
   `pyproject.toml`; it records the requirement.**

## Consequences

- Reproducibility is anchored on version-independent JSON. If a torch/PyG upgrade
  breaks the `.pt` cache, we regenerate it from JSON rather than losing data —
  consistent with ADR-0003's reproducibility stance.
- The pickle/security risk of `.pt` is contained by construction: cache-only,
  gitignored, locally generated, loaded safely, never foreign.
- Cost: a JSON→`.pt` conversion step in PHASE 3 (lives in `features`/dataset
  construction, reading a `graph.schema`-valid JSON and emitting `Data`).
- Memory: our city graphs (≤ ~265k edges) fit comfortably in memory, so PyG
  `InMemoryDataset` is sufficient now. **Not needed yet**, but the escape hatch if
  a future graph exceeds CPU memory is PyG `OnDiskDataset`, which backs storage
  with an on-disk database (SQLite/RocksDB) instead of loading everything into
  memory. We adopt it only if/when a graph stops fitting.

## Alternatives considered

- **All-JSON through training:** simplest and safest, but re-parsing JSON →
  tensors every epoch is wasteful for a 264k-edge graph; rejected for the training
  hot path (JSON stays the source, `.pt` caches the parsed tensors).
- **`.pt` as source of truth (skip JSON):** fastest, but loses schema validation,
  is version-fragile, and pulls the pickle risk into the canonical data; the
  contract layer would be unenforceable. Rejected.
- **Parquet/Feather for data tables + JSON metadata:** columnar, compact, fast,
  framework-agnostic — a legitimate option for *tabular feature storage*. We
  still choose PyG `.pt` for the **training cache** because it is consumed
  directly by the PyG model code in PHASE 4 (native `Data`/`InMemoryDataset`
  workflow) with no per-epoch reassembly. Parquet remains a reasonable future
  option for feature tables if we add them; noted, not adopted now.
- **safetensors instead of `.pt`:** safetensors is a tensor-only format (safe vs
  pickle, zero-copy) — it stores **tensors only**, with string→string metadata,
  and does **not** serialize arbitrary Python objects. A PyG `Data` is not a flat
  tensor dict (it carries structure and arbitrary attributes), so it does **not**
  round-trip as a single safetensors object. It *could* be used by decomposing
  `Data` into named tensors (`x`, `edge_index`, `edge_attr`, masks) plus a
  separate JSON metadata sidecar — a viable safer cache we may revisit — but that
  is more plumbing than `InMemoryDataset` + a version-pinned, locally-trusted
  `.pt`, so we do not adopt it for the first iteration. Honest status: candidate,
  not rejected on merit, deferred on effort.

## References

All verified by fetching the source on 2026-06-30; one line on what each supports.

- **PyTorch `torch.load` docs** — *verified.* Signature
  `torch.load(f, map_location=None, pickle_module=pickle, *, weights_only=True,
  mmap=None, **pickle_load_args)`; current default `weights_only=True`; warning
  "Never load data from an untrusted source"; safe mode restricts the unpickler to
  tensors/primitives/dicts and types added via `add_safe_globals()`.
  https://docs.pytorch.org/docs/stable/generated/torch.load.html
- **PyTorch 2.6 release blog** — *verified.* `weights_only` default flipped from
  `False` to `True` in 2.6 (deprecation started 2.4), as a security improvement.
  https://pytorch.org/blog/pytorch2-6/
- **GHSA-53q9-r3pm-6pq6 / CVE-2025-32434** — *verified.* `torch.load` with
  `weights_only=True` RCE on a crafted legacy `.tar`; affects PyTorch < 2.6.0;
  patched in 2.6.0; CVSS 9.3 (Critical).
  https://github.com/advisories/GHSA-53q9-r3pm-6pq6
- **PyG `torch_geometric.data.Data` docs** — *verified.* `x`
  `[num_nodes, num_node_features]`, `edge_index` COO `[2, num_edges]`, `edge_attr`
  `[num_edges, num_edge_features]`.
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.data.Data.html
- **PyG `OnDiskDataset` docs** — *verified.* Base class for large graph datasets
  that "do not easily fit into CPU memory at once" via a database backend —
  the escape hatch beyond `InMemoryDataset`.
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.data.OnDiskDataset.html
- **safetensors docs** — *verified.* "Simple format for storing tensors safely
  (as opposed to pickle)"; tensor-only with string metadata — does not natively
  hold a PyG `Data` object.
  https://huggingface.co/docs/safetensors/index
- **PyG installation / releases** — *verified (compat ranges).* PyG provides
  binaries for PyTorch 2.6/2.7/2.8; basis for the `torch-geometric>=2.6.0`
  recommendation. Exact tested torch×PyG pin to be fixed when the `[ml]` extra is
  bumped.
  https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html

### Could not independently verify

- The precise enumeration of PyG classes requiring `add_safe_globals` under
  `weights_only=True` (and whether the pinned PyG auto-registers them) — marked as
  an implementation-time check in Decision (3), not asserted here.
