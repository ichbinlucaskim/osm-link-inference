#!/usr/bin/env python3
"""Reproducible, MD5-verified OSM extract fetch (PHASE 1 — ingestion, fetch only).

Implements the reproducibility strategy in docs/decisions/0003:

- Builds a Geofabrik DATED archive URL (alberta-YYMMDD.osm.pbf) from
  conf/data.yaml — never the rolling `-latest` file.
- Downloads into a gitignored data/raw/ directory, idempotently (skips when the
  file is already present AND its MD5 matches).
- Verifies the download against an MD5 checksum: Geofabrik's companion `.md5`
  when available, otherwise an `expected_md5` pinned in config. Mismatch -> the
  bad file is deleted and the script exits non-zero.
- On a 404 (dated archive aged out of Geofabrik's retention window), exits
  non-zero with a recovery message naming the MD5 needed to restore from backup.

This script does NOT construct a graph. Graph construction is PHASE 1 proper and
lands in osm_link_inference.data next session.

Reproducibility guard: refuses to run unless snapshot_date is a real, pinned
YYYY-MM-DD date (rejects unset/empty, "latest", placeholder, and malformed).

OSM data is © OpenStreetMap contributors, licensed under the ODbL. This script
prints that attribution on every run and never re-hosts the downloaded data.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "conf" / "data.yaml"
RAW_DIR = REPO_ROOT / "data" / "raw"
GEOFABRIK_BASE = "https://download.geofabrik.de"

ATTRIBUTION = (
    "OSM data is © OpenStreetMap contributors, available under the Open Database "
    "License (ODbL). See https://www.openstreetmap.org/copyright"
)

_PLACEHOLDER_PREFIX = "<PLACEHOLDER"


def print_attribution() -> None:
    """Emit the ODbL attribution notice. Called on every run."""
    print(ATTRIBUTION)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and parse the data configuration YAML."""
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Config did not parse to a mapping: {path}")
    return config


def _is_placeholder(value: object) -> bool:
    """True if a config value is still an unfilled placeholder."""
    return isinstance(value, str) and value.strip().startswith(_PLACEHOLDER_PREFIX)


def _is_unset(value: object) -> bool:
    """True if a config value is missing, empty, or a placeholder."""
    if value is None:
        return True
    return isinstance(value, str) and (not value.strip() or _is_placeholder(value))


def require_field(config: dict[str, Any], key: str) -> str:
    """Return a required, non-placeholder string config field or fail loud."""
    value = config.get(key)
    if _is_unset(value):
        raise SystemExit(
            f"{key} is unset or a placeholder in conf/data.yaml. Set it before downloading."
        )
    return str(value).strip()


def validate_reproducibility(config: dict[str, Any]) -> None:
    """Fail loud if the snapshot is not pinned to a real date.

    Reproducibility is non-negotiable: OSM/Geofabrik change daily, so an unpinned
    or "latest" snapshot makes any downstream result impossible to reproduce.
    """
    snapshot_date = config.get("snapshot_date")

    if snapshot_date is None or (isinstance(snapshot_date, str) and not snapshot_date.strip()):
        raise SystemExit(
            "snapshot_date is unset in conf/data.yaml. Pin a real YYYY-MM-DD "
            "snapshot before downloading — reproducibility requires it."
        )
    if _is_placeholder(snapshot_date):
        raise SystemExit(
            "snapshot_date is still a placeholder in conf/data.yaml. Replace it "
            "with a real YYYY-MM-DD snapshot date before downloading."
        )
    if str(snapshot_date).strip().lower() == "latest":
        raise SystemExit(
            'snapshot_date is "latest", which is not reproducible. Pin a real '
            "YYYY-MM-DD snapshot date in conf/data.yaml."
        )


def parse_snapshot_date(snapshot_date: str) -> datetime:
    """Parse a YYYY-MM-DD snapshot date, failing loud on a malformed value."""
    try:
        return datetime.strptime(snapshot_date.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise SystemExit(
            f"snapshot_date {snapshot_date!r} is not a valid YYYY-MM-DD date: {exc}"
        ) from exc


def dated_filename(region: str, snapshot_date: str) -> str:
    """Geofabrik dated-archive filename, e.g. 'alberta-240101.osm.pbf'.

    Geofabrik names dated archives <region>-<YYMMDD>.osm.pbf. The YYMMDD form is
    confirmed against the region's raw directory index; we do not guess.
    """
    dt = parse_snapshot_date(snapshot_date)
    return f"{region}-{dt.strftime('%y%m%d')}.osm.pbf"


def build_urls(config: dict[str, Any]) -> tuple[str, str, Path]:
    """Return (pbf_url, md5_url, local_dest) for the pinned dated archive."""
    region = require_field(config, "region")
    region_path = require_field(config, "geofabrik_region_path").strip("/")
    filename = dated_filename(region, str(config["snapshot_date"]))
    pbf_url = f"{GEOFABRIK_BASE}/{region_path}/{filename}"
    md5_url = f"{pbf_url}.md5"
    return pbf_url, md5_url, RAW_DIR / filename


def compute_md5(path: Path) -> str:
    """Streaming MD5 hex digest of a file (handles large .pbf without loading it)."""
    digest = hashlib.md5()  # integrity check vs Geofabrik, not a security primitive
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_companion_md5(md5_url: str) -> str | None:
    """Fetch and parse Geofabrik's companion .md5, or None if unavailable.

    The .md5 file holds '<hexdigest>  <filename>'. Returns the lowercased digest.
    A 404 (companion not retained) or any network error yields None so the caller
    can fall back to the pinned expected_md5.
    """
    try:
        with urllib.request.urlopen(md5_url) as resp:
            raw: str = resp.read().decode("utf-8", "replace")
    except (urllib.error.HTTPError, urllib.error.URLError):
        return None
    tokens = raw.split()
    if not tokens:
        return None
    return tokens[0].strip().lower()


def resolve_expected_md5(config: dict[str, Any], md5_url: str) -> str | None:
    """Resolve the expected MD5: companion preferred, pinned config as fallback.

    If both exist and disagree, that is drift (boundary change / re-init) and we
    fail loud rather than trust either silently.
    """
    companion = fetch_companion_md5(md5_url)
    pinned_raw = config.get("expected_md5")
    pinned = None if _is_unset(pinned_raw) else str(pinned_raw).strip().lower()

    if companion and pinned and companion != pinned:
        raise SystemExit(
            "MD5 drift: Geofabrik companion .md5 "
            f"({companion}) does not match pinned expected_md5 ({pinned}) in "
            "conf/data.yaml. The dated extract may have been re-initialized — "
            "review and re-pin before trusting this snapshot."
        )
    return companion or pinned


def download(url: str, dest: Path) -> None:
    """Stream url to dest, creating parent dirs. Raises HTTPError on 404."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def _retention_message(filename: str, expected: str | None) -> str:
    """Recovery message for a 404'd dated archive (likely retention expiry)."""
    md5_hint = (
        f"expected MD5 = {expected}"
        if expected
        else "expected_md5 is not pinned in conf/data.yaml — pin it so the file "
        "can be recovered and verified"
    )
    return (
        f"Dated archive {filename} returned 404. This snapshot may have aged out "
        f"of Geofabrik's retention window. To recover it from a local or backup "
        f"copy, use the {md5_hint}, or pin a more recent snapshot_date."
    )


def main() -> int:
    """Entry point: attribution, guards, dated-URL fetch, MD5 verification."""
    print_attribution()
    config = load_config()
    validate_reproducibility(config)

    pbf_url, md5_url, dest = build_urls(config)
    expected = resolve_expected_md5(config, md5_url)

    # Idempotent skip: present and verified.
    if dest.exists():
        actual = compute_md5(dest)
        if expected is None:
            raise SystemExit(
                f"{dest} exists but cannot be verified: no companion .md5 and no "
                f"pinned expected_md5. Its MD5 is {actual} — pin this in "
                "conf/data.yaml after manual verification, or delete the file."
            )
        if actual == expected:
            print(f"Already present and MD5-verified, skipping: {dest} (md5 {actual})")
            return 0
        print(f"Existing file failed MD5 ({actual} != {expected}); removing and re-downloading")
        dest.unlink()

    # Download the dated archive.
    try:
        download(pbf_url, dest)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise SystemExit(_retention_message(dest.name, expected)) from exc
        raise SystemExit(f"Download failed ({exc.code}) for {pbf_url}: {exc}") from exc

    # Verify integrity.
    actual = compute_md5(dest)
    if expected is None:
        raise SystemExit(
            f"Downloaded {dest} but cannot verify integrity: no companion .md5 and "
            f"no pinned expected_md5. Computed MD5 = {actual}. Pin this as "
            "expected_md5 in conf/data.yaml after manual verification."
        )
    if actual != expected:
        dest.unlink()
        raise SystemExit(
            f"MD5 mismatch for {dest.name}: expected {expected}, got {actual}. "
            "Deleted the bad file — re-pin snapshot_date/expected_md5 and retry."
        )

    print(
        f"Verified pinned snapshot {config['snapshot_date']} for region "
        f"{config.get('region')!r}: {dest} (md5 {actual})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
