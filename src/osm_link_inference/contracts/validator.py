"""Generic JSON-Schema validation for pipeline payloads (the contract layer).

`validate(payload, "graph")` loads schemas/graph.schema.json and checks the
payload against it, raising ContractError with a clear, located message on
failure. The same entry point will serve split/features/proposal schemas as they
are added — only a new <name>.schema.json file is required.

Engine (ADR-0014): payloads are validated with `fastjsonschema`, which compiles a
schema to straight-line Python once — ~1-2 orders of magnitude faster than
pure-Python `jsonschema` on our quarter-million-element payloads (empirically
21.7x on the real graph), which dominated the test suite. `jsonschema`'s
`Draft202012Validator.check_schema` is retained as the semantic reference: it
asserts each schema is a well-formed draft-2020-12 document at load time. The two
engines were verified to agree on our schemas' invariants (ADR-0005 drivable-class
enum, ADR-0006 observed=>null); the negative-path contract tests are the standing
proof. Semantics — not the engine — are the contract.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, cast

import fastjsonschema
from jsonschema import Draft202012Validator

# schemas/ lives at the repo root: validator.py -> contracts -> osm_link_inference
# -> src -> <repo root>.
SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "schemas"


class ContractError(ValueError):
    """Raised when a payload does not satisfy its named schema."""


@cache
def _load_validator(schema_name: str) -> Callable[[Any], Any]:
    """Load and cache the compiled fast validator for a named schema (ADR-0014).

    The schema is first checked with jsonschema's draft-2020-12 meta-validator (the
    semantic reference), then compiled with fastjsonschema. `use_default=False`
    keeps validation read-only (never mutates the payload).
    """
    path = SCHEMAS_DIR / f"{schema_name}.schema.json"
    if not path.exists():
        raise ContractError(f"Schema not found: {path}")
    with path.open(encoding="utf-8") as fh:
        schema = json.load(fh)
    Draft202012Validator.check_schema(schema)  # semantic reference: schema itself valid
    return cast("Callable[[Any], Any]", fastjsonschema.compile(schema, use_default=False))


def validate(payload: dict[str, Any], schema_name: str) -> None:
    """Validate `payload` against schemas/<schema_name>.schema.json.

    Raises ContractError on the first violation with the failing location and
    message (fastjsonschema fails fast on the first error). Returns None on success.
    """
    validator = _load_validator(schema_name)
    try:
        validator(payload)
    except fastjsonschema.JsonSchemaException as exc:
        # exc.path is like ['data', 'edges', '0', 'highway']; drop the 'data' root.
        parts = [str(p) for p in getattr(exc, "path", [])][1:]
        location = "/".join(parts) or "<root>"
        raise ContractError(
            f"{schema_name}.schema validation failed at '{location}': {exc.message}"
        ) from exc
