# osm-link-inference

GNN-based inference of missing road connections and attributes in OpenStreetMap (OSM) data.

## Problem

OSM is volunteer-edited, so map quality is uneven across regions: roads go unmapped and attributes like lane counts and speed limits are missing or stale. Ride-hailing, navigation, and logistics companies pay for this directly through wrong routing and inaccurate ETAs. The hard, unsolved part is not filling in a label here and there — it is **topological integrity**: proposing connections that keep the road graph routable and correct.

## Approach

A graph neural network proposes candidate links and attributes from the structure and semantics of the surrounding road graph. Deterministic rules then validate that each proposal is topologically sound (turn restrictions, connectivity, no broken components), and humans give final approval before anything reaches the map. ML is one stage of the system, not the whole system — it ranks possibilities; rules and people decide.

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

Evaluation uses **AUC**, **PR-AUC (AP)**, and **Precision@k**. Accuracy is explicitly rejected: the set of possible node pairs is O(N²) while real edges are a tiny fraction of it, so a model that predicts "no edge" everywhere scores near-perfect accuracy and is useless. PR-AUC and Precision@k measure performance where it matters — on the rare positive class and on the top-ranked proposals a human would actually review.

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

The ML stack (`torch`, `torch-geometric`) is in an optional `[ml]` extra and is
not needed for the current data-inspection work. `download_data.py` refuses to
run unless `snapshot_date` is pinned to a real date — "latest" and unset values
are rejected, by design, for reproducibility.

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

Repository skeleton and data governance (ODbL compliance, pinned-snapshot
download path, gitignored raw data) are in place. The pipeline architecture
above is defined; there are no benchmark numbers yet, and this README will not
claim any until they exist. PHASE 1 (graph build from the pinned extract plus
the data validation gate) is next.

### Roadmap

- **First milestone (MVP):** a leakage-safe link-prediction model on a single region that beats a distance-heuristic baseline. This exercises the data layer, the spatial split, the leakage-safe message/supervision edge handling, and the evaluation protocol end to end.
- **Next:** attribute inference (lane count, speed limit, road class) added as a second head on the shared encoder, reusing the same graph and split.
- **Then:** the topology gate, unseen-city evaluation, and the drift-monitoring/retrain loop the architecture already accounts for.
