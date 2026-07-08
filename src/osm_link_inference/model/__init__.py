"""PHASE 4 — inductive GNN encoder + link-prediction head (ml extra: torch/PyG)."""

from osm_link_inference.model.data import build_pyg_data, pyg_data_from_artifacts
from osm_link_inference.model.gnn import (
    HadamardMLPDecoder,
    LinkPredictor,
    SAGEEncoder,
    build_model,
)

__all__ = [
    "HadamardMLPDecoder",
    "LinkPredictor",
    "SAGEEncoder",
    "build_model",
    "build_pyg_data",
    "pyg_data_from_artifacts",
]
