# Pipeline

The canonical, full pipeline diagram (PHASE 0 through PHASE 14) lives in the
repository [README.md](../README.md#pipeline). This document is the working
reference for the pipeline as it is built out phase by phase.

<!--
TODO: keep this in sync with README.md. As each PHASE is implemented, expand the
section below with the concrete module entry points, inputs/outputs, and the
data contracts (schemas/) it depends on. For now the README diagram is the
single source of truth.
-->

## Pipeline diagram (placeholder)

```
[0] PROBLEM DEFINITION
      -> PHASE 1  DATA LAYER          (ingest .pbf -> primal graph -> validation gate)
      -> PHASE 2  SPLIT               (spatial holdout + message/supervision + neg-sampling)
      -> [3]      FEATURE ENGINEERING (structural/semantic/spatial, fit-on-train)
      -> [4]      MODEL DEFINITION    (inductive GNN encoder + link head)
      -> [5-11]   TRAINING            (loop, loss, optim, val, early-stop, HP search)
      -> PHASE 12 THRESHOLD + TOPOLOGY GATE (deterministic integrity check)
      -> PHASE 13 EVALUATION          (test-once, unseen-city, baseline showdown)
      -> PHASE 14 PRODUCTION / OPS     (proposal export, drift, retrain trigger)

ML boundary:
  ML    : link inference + attribute inference (PHASE 4-11)
  rules : topology validation + routing (Dijkstra)
  human : final approval (no auto-edit)
```

> The full annotated diagram is in the README. See it for the per-node detail
> (negative-sampling strategy, leakage guards, metric choices, etc.).

## Graph representation

Default is **primal** (intersections = nodes, road segments = edges), the
OSMnx/industry standard. A **dual** view (road = node, adjacency = edge) is
deferred.

<!-- TODO(ADR): write an ADR in docs/decisions/ recording the primal-vs-dual
     choice and the conditions under which a dual view would be added. -->

## PHASE 1 ingestion notes

<!-- TODO(perf): city extraction should use `osmium extract` to pre-clip each
     city into its own small .pbf ONCE, instead of pyrosm re-parsing the full
     province per city. The latter re-reads the whole ~316 MB Alberta extract for
     every city, which is why the inventory run blew the per-city time-box
     (Calgary 333.5s, Edmonton 269.8s). Note only — not yet implemented. -->

