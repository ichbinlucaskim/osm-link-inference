"""PHASE 4 — training loop, loss, validation, early-stop (ml extra: torch/PyG)."""

from osm_link_inference.training.data import RoleCandidates, TrainingData, load_training_data
from osm_link_inference.training.trainer import predict, seed_everything, train

__all__ = [
    "RoleCandidates",
    "TrainingData",
    "load_training_data",
    "predict",
    "seed_everything",
    "train",
]
