# osm-link-inference

GNN-based inference of missing road connections and attributes in OpenStreetMap (OSM) data.

## Problem

OSM is volunteer-edited, so map quality is uneven across regions: roads go unmapped and attributes like lane counts and speed limits are missing or stale. Ride-hailing, navigation, and logistics companies pay for this directly through wrong routing and inaccurate ETAs. The hard, unsolved part is not filling in a label here and there — it is **topological integrity**: proposing connections that keep the road graph routable and correct.

## Approach

A graph neural network proposes candidate links and attributes from the structure and semantics of the surrounding road graph. Deterministic rules then validate that each proposal is topologically sound (turn restrictions, connectivity, no broken components), and humans give final approval before anything reaches the map. ML is one stage of the system, not the whole system — it ranks possibilities; rules and people decide.

## Results — the honest 3-tier finding

Measured on each city's leakage-safe spatial **test** split (Calgary + Edmonton, two independent intra-city experiments), from one clean run with fair (midrank) ranking metrics:

| tier | method | Calgary AUC | Edmonton AUC | Calgary Hits@20 | Edmonton Hits@20 |
|---|---|---|---|---|---|
| baseline | raw endpoint distance | 0.53 | 0.54 | 0.03 | 0.08 |
| baseline | **stretch** (network ÷ straight-line distance) | 0.69 | 0.71 | 0.05 | 0.10 |
| classic | **GraphSAGE + HadamardMLP** | **0.85** | **0.87** | **0.07** | **0.12** |
| proposed | SEAL / DRNL | 0.85 | 0.86 | 0.008 | 0.002 |

**The finding:** road missing-links are *long on-graph detours* — a hole is a pair that is close in straight-line but far along the existing graph (test-positive on-graph distance median = 750 m; 96–98 % beyond the local search radius). Local-structure methods fail on this three times over: common-neighbour heuristics are dead (near-planar road graphs have no triangles), raw Euclidean distance is weak (geometry alone doesn't see the detour), and SEAL/DRNL's small enclosing subgraphs can't reach the detour (its node labels collapse and scores tie — only 11–16 % unique vs GraphSAGE's 100 %, which is why it loses on ranking). What works is the **detour captured as a scalar feature (`stretch`)**, with a node-based GNN learning a further +0.16 AUC on top. A domain-informed simple feature plus a classic node GNN **beats the complex link-level SOTA**, because the SOTA's local-structure inductive bias is mismatched to long-detour road holes — a *"right tool for the problem"* result.

**How the numbers got honest** (the value here is the governance, not just the model): an initial AUC ~0.80 was inflated by easy negatives → distance-matched negatives dropped it to an honest ~0.55 → which exposed that val/test regions had *no message graph* at all, so the encoder saw nothing → fixed with an inference-time message graph → the stretch feature then worked → SAGE beat it → SEAL didn't. Each step is an [ADR](docs/decisions/); each leakage firewall is test-proven. Full write-up: **[ADR-0026](docs/decisions/0026-three-tier-conclusion.md)**.

Honest caveats: absolute ranking is low (road link prediction is genuinely hard under honest distance-matched negatives — the *gaps* are the trustworthy comparison, not the magnitudes); SAGE and SEAL tie on AUC (SEAL isn't broken, just not better here); we tested one proposed method at one scale (h=2).

## Pipeline

```
┌──────────────────────────────────────────────────────────────────────────┐
│  osm-link-inference — Production Pipeline (Link Prediction, binary)      │
│  GNN-based inference of missing road connections & attributes in OSM     │
└──────────────────────────────────────────────────────────────────────────┘


[0] PROBLEM DEFINITION
    ├─ primary task : edge-level link prediction        → binary (sigmoid/BCE)
    ├─ aux task     : attribute inference (lanes/speed) → multi-class / reg
    ├─ metric       : AUC · AP · Precision@k   ✗ accuracy (severe imbalance)
    └─ success      : beats heuristic baseline ON AN UNSEEN CITY
              │            └─ loss · metric · threshold direction fixed here
              ▼
╔══════════════════════════ PHASE 1 — DATA LAYER ══════════════════════════╗
║                                                                          ║
║ [1a] INGESTION                                                           ║
║      OSM .osm.pbf  (Geofabrik regional extract)                          ║
║      └─ pin snapshot DATE → reproducibility (OSM changes daily)          ║
║              │                                                           ║
║              ▼                                                           ║
║ [1b] GRAPH CONSTRUCTION                                                  ║
║      decide node/edge model → primal (intersection=node, road=edge)      ║
║                                dual   (road=node, adjacency=edge)        ║
║      └─ document the choice = engineering judgment                       ║
║              │                                                           ║
║              ▼                                                           ║
║ [1c] DATA VALIDATION GATE  ◄──────── hard gate                           ║
║      ├─ reject broken graphs (orphan nodes, disconnected components)     ║
║      ├─ per-region quality report (how complete is this city?)           ║
║      └─ FAIL → stop + emit report      PASS → continue                   ║
║                                                                          ║
╚═══════════════════════════════════════╪══════════════════════════════════╝
                                        ▼
╔═════════════════ PHASE 2 — SPLIT (leakage-safe) ═════════════════════════╗
║                                                                          ║
║ [2a] SPATIAL HOLDOUT   ✗ random split                                    ║
║      train cities / val city / test city → geographically disjoint       ║
║      └─ adjacent roads must NOT straddle train/test                      ║
║              │                                                           ║
║              ▼                                                           ║
║ [2b] MESSAGE / SUPERVISION EDGE SPLIT  ◄─── lifeblood of link pred       ║
║      target edges removed from message-passing input                     ║
║      └─ otherwise model sees the answer it must predict                  ║
║              │                                                           ║
║              ▼                                                           ║
║ [2c] NEGATIVE SAMPLING                                                   ║
║      positive = real edges ;  negative = sampled non-edges               ║
║      └─ ratio + hard-negative strategy (structural near-misses)          ║
║                                                                          ║
╚═══════════════════════════════════════╪══════════════════════════════════╝
                                        ▼
[3] FEATURE ENGINEERING
    ├─ structural : degree, betweenness, length, curvature, junction angle
    ├─ semantic   : highway class (one-hot), neighbor class distribution
    ├─ spatial    : node density, normalized coords (cautious — leak risk)
    └─ ★ fit on TRAIN only → transform val/test     ✗ raw coords as feature
              │
              ▼
[4] MODEL DEFINITION
    ├─ encoder : GraphSAGE / GAT  (inductive → required for unseen cities)
    │             └─ ✗ transductive GCN (can't generalize to new graph)
    ├─ heads   : (1) link-prediction head   (2) attribute head [later]
    └─ weight init (Xavier/He), layer/dropout structure declared
              │
              ▼
┌──────────────────── TRAINING LOOP (per epoch) ───────────────────────────┐
│                                                                          │
│  [5] FORWARD        node/edge feats → encoder → edge embedding           │
│            ▼                                                             │
│  [6] OUTPUT ACT     sigmoid → edge-existence probability (0~1)           │
│            ▼                                                             │
│  [7] LOSS           BCE  + class weight (imbalance)  + L2 / dropout      │
│            ▼                                                             │
│  [8] BACKWARD       backprop gradients                                   │
│            ▼                                                             │
│  [9] OPTIMIZER      Adam → update W (lr schedule)                        │
│            ▼                                                             │
│  [10] VALIDATION    val AUC/AP every epoch → early stop · checkpoint     │
│                                                                          │
└───────────────────────────────────────╪──────────────────────────────────┘
                                        ▼
[11] HYPERPARAMETER TUNING
     lr · #layers · dropout · sampling ratio · hidden dim
     └─ search driven by val metric → repeat [4]~[10]
              │
              ▼
╔═══════════ PHASE 12 — THRESHOLD + TOPOLOGY GATE (deterministic) ═════════╗
║                                                                          ║
║ [12a] THRESHOLD SELECTION    ✗ fixed 0.5                                 ║
║       cut chosen by PR curve / cost trade-off on val                     ║
║              │                                                           ║
║              ▼                                                           ║
║ [12b] TOPOLOGICAL INTEGRITY CHECK  ◄─── ML proposes, RULES dispose       ║
║       ├─ turn-restriction & semantic-rule violations filtered            ║
║       ├─ dead-end / disconnected-component repair priority               ║
║       └─ deterministic — NOT learned                                     ║
║              │                                                           ║
║              ▼                                                           ║
║ [12c] CONFIDENCE ROUTING                                                 ║
║       high conf → proposal queue   |   low conf → HUMAN REVIEW           ║
║       └─ never auto-edit OSM (bot-policy respect)                        ║
║                                                                          ║
╚═══════════════════════════════════════╪══════════════════════════════════╝
                                        ▼
╔══════════════════════ PHASE 13 — EVALUATION ═════════════════════════════╗
║                                                                          ║
║ [13a] TEST SET  — run once                                               ║
║       AUC · PR-AUC · Precision@k · confusion matrix                      ║
║              │                                                           ║
║              ▼                                                           ║
║ [13b] UNSEEN-CITY GENERALIZATION  ◄─── the real test                     ║
║       train on cities A,B → evaluate on city C (never seen)              ║
║              │                                                           ║
║              ▼                                                           ║
║ [13c] BASELINE SHOWDOWN                                                  ║
║       GNN  vs  distance/heuristic baseline → must win                    ║
║              │                                                           ║
║              ▼                                                           ║
║ [13d] HONEST GAP REPORT                                                  ║
║       train-city score  vs  unseen-city score → report the drop          ║
║                                                                          ║
╚═══════════════════════════════════════╪══════════════════════════════════╝
                                        ▼
╔══════════════════ PHASE 14 — PRODUCTION / OPERATIONS ════════════════════╗
║                                                                          ║
║ [14a] OUTPUT       confidence-tagged proposals → GeoJSON / OSM XML       ║
║                    └─ consumable by downstream GIS ; not auto-applied    ║
║ [14b] MONITORING   data drift — OSM evolves → track input distribution   ║
║ [14c] RETRAIN      drift threshold breached → trigger retrain [→ PHASE 1]║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝

   ┌─────────────────────────────────────────────────────────────────┐
   │  ML boundary                                                    │
   │    ML       : link inference · attribute inference (PHASE 4~11) │
   │    rules    : topology validation · routing (Dijkstra)          │
   │    human    : final approval (no auto-edit)                     │
   └─────────────────────────────────────────────────────────────────┘
```

## ML boundary

The system draws a hard line between what is learned and what is not.

- **ML** handles link inference and attribute inference (PHASES 4–11). It ranks candidate edges and attribute values by probability.
- **Deterministic rules** handle topology validation and routing. A proposal that violates a turn restriction, breaks connectivity, or leaves a dead end is rejected by code, not by a model. Routing checks use Dijkstra, not learned scores.
- **Humans** give final approval. The system never auto-edits OSM; it emits proposals for review, in line with OSM bot policy.

## Task & metrics

The primary task is **binary link prediction**: given a pair of nodes, should an edge exist between them? The model emits an edge-existence probability through a sigmoid and is trained with binary cross-entropy.

Evaluation uses **AUC**, **PR-AUC (AP)**, and the ranking metrics **Hits@K** and **MRR** (plus Precision@k). Accuracy is explicitly rejected: the set of possible node pairs is O(N²) while real edges are a tiny fraction of it, so a model that predicts "no edge" everywhere scores near-perfect accuracy and is useless. PR-AUC and the ranking metrics measure performance where it matters — on the rare positive class and on the top-ranked proposals a human would actually review. Every model is reported against a **distance-only and a stretch-only baseline** on the same split (the encoder-lift protocol, [ADR-0021](docs/decisions/0021-distance-matched-negatives-and-encoder-lift.md)); ranking metrics use midrank tie handling so a model with many tied scores cannot be flattered.

## What makes this production-grade

- **Data validation gate (PHASE 1c)** — broken graphs (orphan nodes, disconnected components) are rejected before training, with a per-region quality report. Bad input fails loudly instead of silently degrading the model.
- **Spatial leakage-safe split (PHASE 2)** — train, validation, and test are geographically disjoint cities, and target edges are removed from the message-passing input so the model cannot see the answer it must predict. Random splits and shared message/supervision edges both leak; neither is used.
- **Topology gate (PHASE 12)** — ML proposes, deterministic rules dispose. The threshold is chosen from the PR curve rather than fixed at 0.5, and every proposal passes a topological integrity check before it can enter the queue.
- **Unseen-city generalization and baseline showdown (PHASE 13)** — success is defined as beating a distance/heuristic baseline on a city the model has never seen, reported alongside the honest train-city vs unseen-city performance gap.
- **Drift monitoring and retrain (PHASE 14)** — OSM evolves daily, so the input distribution is tracked and a breached drift threshold triggers retraining from PHASE 1.

## Quickstart

Python 3.11+ is required.

```bash
pip install -e ".[dev]"        # code + dev tooling (ruff, mypy, pytest)
# edit conf/data.yaml: set region, geofabrik_url, and a pinned snapshot_date
python scripts/download_data.py
```

`download_data.py` refuses to run unless `snapshot_date` is pinned to a real date
— "latest" and unset values are rejected, by design, for reproducibility.

The ML stack (`torch`, `torch-geometric`, plus `pyg-lib` for neighbor sampling) is in
the optional `[ml]` extra.

## Reproduce

The whole 3-tier result is one command on an activated venv with the `[ml]` extra:

```bash
pip install -e ".[ml]"
pip install pyg-lib==0.5.0 -f https://data.pyg.org/whl/torch-2.6.0+cpu.html   # neighbor-sampling backend
make reproduce                       # data → PHASE 1–3 (fast) → train (long) → the 3-tier table
```

**Determinism.** Seed `42` across `conf/{split,train,seal}.yaml`; data is a **dated,
MD5-verified** Geofabrik extract pinned in `conf/data.yaml` ([ADR-0003](docs/decisions/)),
never `-latest`. Same inputs → same splits, negatives, features, and (seeded) training.

`make reproduce` runs, in order:

| step | cost | produces |
|---|---|---|
| `download_data` | seconds (network) | pinned, MD5-checked `.osm.pbf` |
| `build_graph` → `run_gate` | fast, torch-free | `graph_*.json`, `quality_report_*.json` (hard gate) |
| `run_split` → `run_message_split` → `run_negative_sampling` | fast, torch-free | leakage-safe `split_*.json` (spatial holdout, per-region message/supervision, distance-matched negatives) |
| `run_features` → `build_pyg_data` | ~20 s/city | `features_*.npz` (incl. `stretch`), `pyg_*.pt` |
| `train.py` / `train_seal.py` `--city {calgary,edmonton}` | **LONG** | per-city `checkpoint_{city}.pt` / `checkpoint_seal_{city}.pt` + `predictions_*_{city}.json` |
| `eval_encoder_lift.py --city …` | minutes | the **3-tier table** (raw_dist \| stretch \| SAGE \| SEAL) |

The training steps are long and **stream per-epoch logs** (startup counts, `epoch E \| step
S/… \| loss`, per-epoch `val_AUC/AP/MRR/Hits@K`, checkpoint/early-stop) — watch the log,
don't poll; `Ctrl-C` is safe (the best checkpoint is already on disk). Final numbers print
in the `eval_encoder_lift` step. To run one phase at a time, invoke the scripts above
individually (PHASE 1–3 scripts do both cities; `train`/`train_seal`/`eval` take `--city`).

## Data & License

The code in this repository and the OpenStreetMap data it operates on are
licensed separately. Read this section before redistributing anything.

- **Code:** MIT (see [LICENSE](LICENSE)).
- **Data:** © OpenStreetMap contributors, available under the
  [Open Database License (ODbL) 1.0](https://www.openstreetmap.org/copyright).
- **Source:** OSM `.osm.pbf` regional extracts from
  [Geofabrik](https://download.geofabrik.de/), pinned to a snapshot date for
  reproducibility (OSM changes daily, so an unpinned extract is not reproducible).
- **No redistribution of raw data:** raw OSM extracts and graph dumps derived
  from them are **not** committed to this repository. Fetch them yourself with
  `scripts/download_data.py`. This respects ODbL share-alike (we do not re-host)
  and keeps the repo clean.
- **Derivative Databases vs. produced works:** a substantial extraction of OSM
  into a training set is a Derivative Database and remains under ODbL. The
  model's **predictions/proposals** (a produced work) are not themselves
  encumbered by ODbL, though attribution to OpenStreetMap is still expected.
- **Output:** confidence-tagged proposals as GeoJSON or OSM XML, consumable by
  downstream GIS tooling. Output is never auto-applied to OSM.

## Status

The leakage-safe pipeline is built and exercised end to end on two cities (Calgary, Edmonton): data layer + validation gate (PHASE 1), spatial holdout + node-pair message/supervision split + distance-matched negatives (PHASE 2), message-graph structural features including `stretch` (PHASE 3), and the model layer — GraphSAGE and SEAL/DRNL — with the leakage-safe encoder-lift evaluation (PHASE 4). The 3-tier result above is the headline. Note the implemented split is **intra-city** spatial holdout (k-means blocks within a city, [ADR-0009](docs/decisions/0009-spatial-holdout-split.md)), with val/test given an inference-time message graph ([ADR-0023](docs/decisions/0023-inference-time-message-graph-val-test.md)); the JSON contracts are the source of truth and every inter-module payload is schema-validated. 109 tests cover the leakage firewalls and metric correctness. Training now writes **per-city** checkpoints (`checkpoint_{city}.pt` / `checkpoint_seal_{city}.pt`), so the two cities never overwrite each other.

## Future work

- **PHASE 13 — unseen-city transfer:** train on Calgary and test on the never-seen Edmonton (today's numbers are two independent intra-city experiments, which show the finding replicates but are not a transfer test).
- **PHASE 12 — topology gate** (deterministic integrity check) and the **attribute head** (a second head on the shared encoder for lanes/speed/class).
- **GPS-trajectory detour evidence** (the industry signal for road holes; `stretch` is its structural proxy) and a **larger-h SEAL ablation** / `stretch_cutoff_m` tuning.

## Decision record

Every non-trivial decision is recorded as an ADR in [`docs/decisions/`](docs/decisions/) — written before the code it governs. Highlights: spatial holdout (0009), message/supervision + node-pair firewall (0010/0020), distance-matched negatives + encoder-lift protocol (0021), stretch/path features (0022), the val/test inference-time message graph (0023), SEAL/DRNL + scalability (0024/0025), and the **3-tier conclusion (0026)**.
