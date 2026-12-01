"""Load and validate the versioned JSON contracts in this directory.

Usage:
    from chiruta.contracts.loader import validate
    validate(instance, "run_result.v1")   # raises ContractValidationError on failure
    validate(instance)                    # dispatches on instance["contract"]
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

_CONTRACTS_DIR = Path(__file__).resolve().parent

CONTRACT_NAMES = (
    "strategy_spec.v1",
    "strategy_spec.v2",
    "exploration_spec.v1",
    "run_request.v1",
    "run_result.v1",
    "report_bundle.v1",
    "entitlement.v1",
    "capability_manifest.v1",
    "mcp_result.v1",
)


class ContractError(ValueError):
    """Unknown contract name or unloadable schema file."""


class ContractValidationError(ContractError):
    """An instance failed validation against its contract schema."""

    def __init__(self, contract: str, errors: list) -> None:
        self.contract = contract
        self.errors = errors
        details = "; ".join(
            f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in errors
        )
        super().__init__(f"{contract}: {len(errors)} validation error(s): {details}")


@lru_cache(maxsize=None)
def load_schema(contract: str) -> dict:
    """Return the parsed JSON Schema for a contract name like 'run_result.v1'."""
    if contract not in CONTRACT_NAMES:
        known = ", ".join(CONTRACT_NAMES)
        raise ContractError(f"unknown contract {contract!r}; known contracts: {known}")
    path = _CONTRACTS_DIR / f"{contract}.json"
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError as exc:
        raise ContractError(f"schema file missing for {contract!r}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"schema file for {contract!r} is not valid JSON: {exc}") from exc


@lru_cache(maxsize=None)
def _validator(contract: str) -> Draft202012Validator:
    schema = load_schema(contract)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate(instance: dict, contract: str | None = None) -> dict:
    """Validate an instance against its contract; return the instance unchanged.

    If contract is omitted, dispatch on the instance's own 'contract' field.
    Raises ContractValidationError listing every violation, not just the first.
    """
    if contract is None:
        contract = instance.get("contract") if isinstance(instance, dict) else None
        if not contract:
            raise ContractError(
                "instance has no 'contract' field; pass the contract name explicitly"
            )
    errors = sorted(
        _validator(contract).iter_errors(instance),
        key=lambda e: [str(p) for p in e.absolute_path],
    )
    if errors:
        raise ContractValidationError(contract, errors)
    return instance


def is_valid(instance: dict, contract: str | None = None) -> bool:
    """True if the instance validates; False on any contract failure."""
    try:
        validate(instance, contract)
    except ContractError:
        return False
    return True
