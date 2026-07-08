"""Shared session-scoped fixtures for the real-city test data.

The [2c] negative sampler (`sample_negatives`) runs over ~240k nodes and was the
suite's dominant cost when every test re-sampled independently (~9x). These
session-scoped factory fixtures build each city's graph / saved split / sampled
negatives ONCE and share them across all test files.

Scope = session (not module): the payloads are read-only inputs — no test mutates
the shared instance (the negative sampler itself copies the split top-level and
never touches the graph), so a single shared instance across the whole run is safe
and maximises reuse. Determinism is unchanged: the sampler is seeded from
conf/split.yaml, so the shared negatives are byte-identical to a fresh sample
(asserted by test_negatives_reproducible). Any test needing to mutate must take a
copy; none currently do.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osm_link_inference.features import FeaturesResult, extract_features
from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import load_split_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SNAPSHOT = "2026-06-29"

GraphFactory = Callable[[str], dict[str, Any]]
FeaturesFactory = Callable[[str], FeaturesResult]


def city_paths(city: str) -> tuple[Path, Path]:
    """(graph_path, split_path) for a city (case-insensitive)."""
    c = city.lower()
    return (
        ARTIFACTS_DIR / f"graph_{c}_{SNAPSHOT}.json",
        ARTIFACTS_DIR / f"split_{c}_{SNAPSHOT}.json",
    )


@pytest.fixture(scope="session")
def import_is_torch_free() -> Callable[[str], bool]:
    """Return a checker: does importing `module` (in a fresh interpreter) avoid torch?

    Robust ML-boundary check (ADR: core deterministic modules stay torch-free). A fresh
    subprocess is required because torch, once any ml test imports it, stays in this
    process's sys.modules for the whole session — so a global `"torch" not in
    sys.modules` assertion is unreliable. This imports the core module alone and checks
    torch was not pulled in transitively.
    """

    def check(module: str) -> bool:
        code = f"import {module}, sys; sys.exit(1 if 'torch' in sys.modules else 0)"
        return subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

    return check


@pytest.fixture(scope="session")
def split_config() -> dict[str, Any]:
    """conf/split.yaml, loaded once."""
    return load_split_config()


@pytest.fixture(scope="session")
def real_graph() -> GraphFactory:
    """city -> referentially-clean graph payload, loaded once per city (read-only)."""
    cache: dict[str, dict[str, Any]] = {}

    def get(city: str) -> dict[str, Any]:
        if city not in cache:
            cache[city] = json.loads(city_paths(city)[0].read_text())
        return cache[city]

    return get


@pytest.fixture(scope="session")
def split_input() -> GraphFactory:
    """city -> saved [2a]/[2b] split payload, loaded once per city (read-only)."""
    cache: dict[str, dict[str, Any]] = {}

    def get(city: str) -> dict[str, Any]:
        if city not in cache:
            cache[city] = json.loads(city_paths(city)[1].read_text())
        return cache[city]

    return get


@pytest.fixture(scope="session")
def features_config() -> dict[str, Any]:
    """conf/features.yaml, loaded once."""
    cfg: dict[str, Any] = yaml.safe_load((REPO_ROOT / "conf" / "features.yaml").read_text())
    return cfg


@pytest.fixture(scope="session")
def extracted_features(
    real_graph: GraphFactory, sampled_split: GraphFactory, features_config: dict[str, Any]
) -> FeaturesFactory:
    """city -> PHASE 3 FeaturesResult, extracted ONCE per city (betweenness is ~18s).

    Read-only and shared; the extractor is deterministic (seeded betweenness), so a
    twice-run is identical (test_features_reproducible).
    """
    cache: dict[str, FeaturesResult] = {}

    def get(city: str) -> FeaturesResult:
        if city not in cache:
            cache[city] = extract_features(
                real_graph(city), sampled_split(city), features_config, do_validate=False
            )
        return cache[city]

    return get


@pytest.fixture(scope="session")
def sampled_split(
    real_graph: GraphFactory, split_input: GraphFactory, split_config: dict[str, Any]
) -> GraphFactory:
    """city -> split with negatives[] sampled ONCE per city (the expensive step).

    Seeded, so identical to a fresh sample (test_negatives_reproducible). Shared
    read-only across every 2c test; validated once in test_output_validates_against_schema.
    """
    cache: dict[str, dict[str, Any]] = {}

    def get(city: str) -> dict[str, Any]:
        if city not in cache:
            cache[city] = sample_negatives(
                split_input(city), real_graph(city), split_config, do_validate=False
            )
        return cache[city]

    return get
