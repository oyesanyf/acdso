"""Data-pipeline schema, statistical distribution contracts, and typed execution gates."""

from __future__ import annotations

from acdso.contracts.schema import (
    VALID_COLUMN_DTYPES,
    ColumnContract,
    DataFrameContract,
    infer_series_contract_dtype,
    normalize_column_dtype,
)
from acdso.contracts.typed_pipeline import TypedPipelineGate, ValidatedTabularFrame
from acdso.contracts.validator import (
    ContractReport,
    ContractViolation,
    DataContractError,
    matches_column_dtype,
    validate_dataframe_contract,
    validate_with_external_adapters,
)

__all__ = [
    "VALID_COLUMN_DTYPES",
    "ColumnContract",
    "DataFrameContract",
    "ContractViolation",
    "ContractReport",
    "DataContractError",
    "ValidatedTabularFrame",
    "TypedPipelineGate",
    "infer_series_contract_dtype",
    "normalize_column_dtype",
    "matches_column_dtype",
    "validate_dataframe_contract",
    "validate_with_external_adapters",
]
