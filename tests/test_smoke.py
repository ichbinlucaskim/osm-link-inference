"""Smoke test: the package imports and exposes a version string."""

from __future__ import annotations

import osm_link_inference


def test_package_imports() -> None:
    """The top-level package imports without error."""
    assert osm_link_inference is not None


def test_version_is_importable() -> None:
    """A non-empty __version__ is exposed."""
    assert isinstance(osm_link_inference.__version__, str)
    assert osm_link_inference.__version__
