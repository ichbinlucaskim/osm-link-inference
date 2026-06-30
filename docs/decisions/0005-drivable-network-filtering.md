# ADR 0005 — Drivable-network filtering (exclude `service`)

- Status: Accepted
- Date: 2026-06-30

## Context

We are building a GNN pipeline to infer missing road connections and attributes
in OSM. The graph is primal (ADR-0004): intersections = nodes, road segments =
edges. Before fixing `graph.schema`, we have to decide which `highway` classes
constitute the network we train on.

Our measured inventory of the Alberta extract (snapshot 2026-06-29; see
`artifacts/data_inventory_*.txt`) for Calgary and Edmonton shows the `service`
class **dominates** the raw drive network as parsed by pyrosm (whose `"driving"`
filter *includes* service):

- **Calgary:** `service` 161,123 edges vs `residential` 140,093 — `service` is
  the single largest class (≈38% of all 424,991 edges).
- **Edmonton:** `service` 134,030 vs `residential` 100,360 — likewise the largest
  (≈40% of all 337,801 edges).

Including `service` pulled the simplified mean node degree to **2.78** in both
cities — **below** the ~3–4 expected for primal road networks — because service
ways (parking-lot aisles, driveways, alleys) attach many low-degree leaf nodes
that are not part of the through-road topology. `service` ways largely represent
private/parking microstructure, not the public through-road network that
routing/ETA applications — our motivating use case — care about.

Notably, this is a tooling artifact: pyrosm's `"driving"` network *includes*
service, whereas OSMnx's `network_type="drive"` filter *excludes* it by default
(see References). Our inventory used pyrosm, which is why service appeared at all.

## Decision

Filter the graph to the **drivable through-road network** and **exclude
`service`**, along with other non-drivable classes (`footway`, `path`,
`cycleway`, `pedestrian`, `steps`, `track`, `bridleway`, `busway`,
`living_street`, `services`, `bus_stop`, `rest_area`, `construction`,
`proposed`/`planned`, `road`, and similar).

**Include** these `highway` classes plus their `_link` variants:

    motorway, trunk, primary, secondary, tertiary, unclassified, residential

This is a **hard, total exclusion** (option A — drivable classes only), not a
configurable toggle. We choose a single clean, standard, reproducible network
that matches established practice. Revisiting `service` as an experiment is
possible future work, but the committed default is full exclusion.

Applying this include-list to the measured inventory (arithmetic on the recorded
class distribution, not a re-run):

| City     | Edges before (incl. service) | Edges after (drivable) | Dropped |
|----------|------------------------------|------------------------|---------|
| Calgary  | 424,991                      | ≈263,421               | ≈38%    |
| Edmonton | 337,801                      | ≈203,194               | ≈40%    |

The dropped fraction is almost entirely `service`.

## Consequences

- Mean degree moves toward the literature-standard ~3–4; the graph reflects the
  genuine through-road topology, so "missing link" inference is meaningful rather
  than dominated by parking-lot noise.
- Training data shrinks (~38–40% fewer edges) but is cleaner and more comparable
  across cities — this helps PHASE 13 unseen-city generalization.
- The included-class list becomes part of the `graph.schema` contract: `highway`
  is a required field constrained to this enum, and edges outside it are dropped
  at ingestion (PHASE 1).
- A `highway` → default-speed mapping (used by routing/ETA when `maxspeed` is
  absent — and `maxspeed` is only ~19–33% populated in our data) is enabled by
  this clean class set and can serve as a **heuristic baseline** for PHASE 13:
  the GNN must beat it.
- We must record before/after edge counts (table above) so the reduction is
  transparent and reproducible.

## Alternatives considered

- **B — exclude by default but configurable via `conf`:** more flexible (lets us
  later measure "service included vs excluded"), but adds branching to the
  contract and risks inconsistent graphs across runs. Rejected as the committed
  default in favor of a single clean standard; the experiment can run off a
  branch if ever needed.
- **C — keep `service` as a distinct feature/flag:** most information-preserving
  but most complex; mixes parking-lot microstructure into a through-road
  inference task, muddying the signal. Rejected for the first iteration.
- **Major-roads-only (motorway/trunk/primary):** used by some national-scale
  routing/analysis work, but far too sparse for city-level missing-link
  inference, which needs residential/tertiary detail. Rejected.

## References

Each was checked against the source; what it supports and the confidence level
is noted.

- **OSMnx `network_type="drive"` filter (G. Boeing, OSMnx)** — *verified.* The
  de-facto standard library for OSM street-network analysis defines the drivable
  network to **exclude `service`** (along with footway, path, cycleway,
  pedestrian, steps, track, bridleway, bus_guideway, etc.); a separate
  `"drive_service"` preset exists precisely for when service roads *are* wanted.
  This is the strongest precedent for excluding service and directly explains our
  pyrosm-vs-OSMnx discrepancy.
  https://github.com/gboeing/osmnx-examples/blob/main/notebooks/08-custom-filters-infrastructure.ipynb
- **Mapzen OSMLR roadway hierarchy** — *verified.* Defines the standard roadway
  hierarchy over OSM `highway` tags: Highway level (motorway/trunk/primary +
  links), Arterial level (secondary/tertiary), Local level
  (residential/unclassified). `service` is **not** part of this through-road
  hierarchy — supporting our included-class list.
  https://www.mapzen.com/blog/osmlr-2nd-technical-preview/
- **"OpenStreetMap: Challenges and Opportunities in Machine Learning and Remote
  Sensing" — Vargas, Srivastava, Tuia, Falcão (arXiv:2007.06277)** — *verified
  real; characterization softened.* A survey of ML for OSM covering both
  improving OSM coverage/quality and using OSM to train models. Motivates the
  broader problem (heterogeneous OSM quality, road completion). I could not
  verify a specific "node-pair / node-degree missing-road" method inside it, so
  it is cited as general motivation, not for a precise technique.
  https://arxiv.org/abs/2007.06277
- **"Demand, Supply, and Performance of Street-Hail Taxi" — Zhang & Ghanem
  (arXiv:1909.12861)** — *verified real; specific filtering claim NOT confirmed.*
  A street-segment-level NYC road-network study in the street-hail/taxi domain
  (our motivating use case). I could confirm the paper and its domain but **could
  not** confirm from the abstract or an available full-text rendering that it
  explicitly excludes `service`/`footway` with the exact include-list. Cited as
  domain precedent for drivable street-network modeling, not as a verbatim source
  for the class list.
  https://arxiv.org/abs/1909.12861

### Reference that was checked and rejected

- **arXiv:2603.26440** — the brief that motivated this ADR cited this ID for a
  "UK national driving-network deep-learning study (osmium → pyrosm → OSMnx,
  highway→speed mapping)." On verification the ID resolves to *"Interpretable
  long-term traffic modelling on national road networks using theory-informed
  deep learning"* (Li, Chen, Shimoda, Jin) — UK traffic-volume forecasting with
  no osmium/pyrosm/OSMnx drivable-extraction or highway→speed content. It does
  **not** support the claim and is **not** cited. The drivable-only extraction +
  default-speed-by-highway-class practice it was meant to support is instead
  grounded in OSMnx above (incl. `ox.routing.add_edge_speeds`, which imputes
  free-flow speeds per highway class when `maxspeed` is missing).
