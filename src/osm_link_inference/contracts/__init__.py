"""Schema-validation helpers shared by all modules (the contract layer)."""

from osm_link_inference.contracts.validator import ContractError, validate

__all__ = ["ContractError", "validate"]
