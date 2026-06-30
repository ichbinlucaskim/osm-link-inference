"""Generic JSON-Schema validation for pipeline payloads (the contract layer).

`validate(payload, "graph")` loads schemas/graph.schema.json and checks the
payload against it, raising ContractError with a clear, located message on
failure. The same entry point will serve split/features/proposal schemas as they
are added — only a new <name>.schema.json file is required.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

# schemas/ lives at the repo root: validator.py -> contracts -> osm_link_inference
# -> src -> <repo root>.
SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "schemas"


class ContractError(ValueError):
    """Raised when a payload does not satisfy its named schema."""


@cache
def _load_validator(schema_name: str) -> Draft202012Validator:
    """Load and cache the draft 2020-12 validator for a named schema."""
    path = SCHEMAS_DIR / f"{schema_name}.schema.json"
    if not path.exists():
        raise ContractError(f"Schema not found: {path}")
    with path.open(encoding="utf-8") as fh:
        schema = json.load(fh)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate(payload: dict[str, Any], schema_name: str) -> None:
    """Validate `payload` against schemas/<schema_name>.schema.json.

    Raises ContractError on the first (deepest-sorted) violation with the failing
    location and message. Returns None on success.
    """
    validator = _load_validator(schema_name)
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        location = "/".join(str(part) for part in first.path) or "<root>"
        raise ContractError(
            f"{schema_name}.schema validation failed at '{location}': "
            f"{first.message} ({len(errors)} error(s) total)"
        )
