"""SI Dimensional Analysis, Physical Units, Dimensional Contracts & Buckingham-Pi Theorem.

Implements an exact 7-component SI dimension algebra `(M, L, T, I, Theta, N, J)`
corresponding directly to the Lean 4 formalization in `lean/AcdsoFormal/Physics.lean`,
compound unit parsing with metric prefixes and affine temperature scales,
dataframe unit-consistency validation & SI normalization, and exact rational
Gauss-Jordan nullspace extraction for Buckingham-Pi dimensionless groups.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SI_BASIS_NAMES: Tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")
SI_BASIS_UNITS: Tuple[str, ...] = ("kg", "m", "s", "A", "K", "mol", "cd")


class DimensionalConsistencyError(ValueError):
    """Raised when an operation or equation violates physical dimensional homogeneity."""


@dataclass(frozen=True)
class DimensionVector:
    """Exact integer SI base dimension exponent vector `(M, L, T, I, Theta, N, J)`."""

    mass: int = 0
    length: int = 0
    time: int = 0
    current: int = 0
    temperature: int = 0
    amount: int = 0
    luminous: int = 0

    def as_tuple(self) -> Tuple[int, int, int, int, int, int, int]:
        return (
            self.mass,
            self.length,
            self.time,
            self.current,
            self.temperature,
            self.amount,
            self.luminous,
        )

    @property
    def is_dimensionless(self) -> bool:
        return self.as_tuple() == (0, 0, 0, 0, 0, 0, 0)

    def __mul__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            mass=self.mass + other.mass,
            length=self.length + other.length,
            time=self.time + other.time,
            current=self.current + other.current,
            temperature=self.temperature + other.temperature,
            amount=self.amount + other.amount,
            luminous=self.luminous + other.luminous,
        )

    def __truediv__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            mass=self.mass - other.mass,
            length=self.length - other.length,
            time=self.time - other.time,
            current=self.current - other.current,
            temperature=self.temperature - other.temperature,
            amount=self.amount - other.amount,
            luminous=self.luminous - other.luminous,
        )

    def __pow__(self, exponent: int) -> "DimensionVector":
        k = int(exponent)
        return DimensionVector(
            mass=self.mass * k,
            length=self.length * k,
            time=self.time * k,
            current=self.current * k,
            temperature=self.temperature * k,
            amount=self.amount * k,
            luminous=self.luminous * k,
        )

    def format_si(self) -> str:
        parts: List[str] = []
        for unit_sym, exp in zip(SI_BASIS_UNITS, self.as_tuple()):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(unit_sym)
            else:
                parts.append(f"{unit_sym}^{exp}")
        return "*".join(parts) if parts else "1"


DIMENSIONLESS = DimensionVector()


@dataclass(frozen=True)
class ParsedUnit:
    """Parsed physical unit with exact SI dimension vector, scale factor, and optional offset."""

    expression: str
    dimension: DimensionVector
    scale_to_si: float = 1.0
    offset_to_si: float = 0.0

    def to_si(self, value: float) -> float:
        return float(value) * self.scale_to_si + self.offset_to_si

    def from_si(self, si_value: float) -> float:
        return (float(si_value) - self.offset_to_si) / self.scale_to_si

    def convert_array_to_si(self, arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.asarray(np.asarray(arr, dtype=float) * self.scale_to_si + self.offset_to_si, dtype=float)

    def is_compatible_with(self, other: "ParsedUnit") -> bool:
        return self.dimension == other.dimension

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "dimension": list(self.dimension.as_tuple()),
            "si_formula": self.dimension.format_si(),
            "scale_to_si": self.scale_to_si,
            "offset_to_si": self.offset_to_si,
            "is_dimensionless": self.dimension.is_dimensionless,
        }


# Base & derived physics unit registry: symbol -> (DimensionVector, scale_to_si, offset_to_si)
_UNIT_REGISTRY: Dict[str, Tuple[DimensionVector, float, float]] = {
    "1": (DIMENSIONLESS, 1.0, 0.0),
    "dimensionless": (DIMENSIONLESS, 1.0, 0.0),
    "rad": (DIMENSIONLESS, 1.0, 0.0),
    "sr": (DIMENSIONLESS, 1.0, 0.0),
    "deg": (DIMENSIONLESS, math.pi / 180.0, 0.0),
    "%": (DIMENSIONLESS, 0.01, 0.0),
    "nucleon": (DIMENSIONLESS, 1.0, 0.0),
    "nucleus": (DIMENSIONLESS, 1.0, 0.0),
    "proton": (DIMENSIONLESS, 1.0, 0.0),
    "neutron": (DIMENSIONLESS, 1.0, 0.0),
    "POT": (DIMENSIONLESS, 1.0, 0.0),
    # Base SI
    "kg": (DimensionVector(mass=1), 1.0, 0.0),
    "g": (DimensionVector(mass=1), 1e-3, 0.0),
    "t": (DimensionVector(mass=1), 1e3, 0.0),
    "amu": (DimensionVector(mass=1), 1.66053906660e-27, 0.0),
    "m": (DimensionVector(length=1), 1.0, 0.0),
    "angstrom": (DimensionVector(length=1), 1e-10, 0.0),
    "AU": (DimensionVector(length=1), 1.495978707e11, 0.0),
    "ly": (DimensionVector(length=1), 9.4607304725808e15, 0.0),
    "pc": (DimensionVector(length=1), 3.0856775814913673e16, 0.0),
    "s": (DimensionVector(time=1), 1.0, 0.0),
    "sec": (DimensionVector(time=1), 1.0, 0.0),
    "min": (DimensionVector(time=1), 60.0, 0.0),
    "h": (DimensionVector(time=1), 3600.0, 0.0),
    "hr": (DimensionVector(time=1), 3600.0, 0.0),
    "day": (DimensionVector(time=1), 86400.0, 0.0),
    "yr": (DimensionVector(time=1), 31557600.0, 0.0),
    "A": (DimensionVector(current=1), 1.0, 0.0),
    "K": (DimensionVector(temperature=1), 1.0, 0.0),
    "degC": (DimensionVector(temperature=1), 1.0, 273.15),
    "C_temp": (DimensionVector(temperature=1), 1.0, 273.15),
    "degF": (DimensionVector(temperature=1), 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
    "mol": (DimensionVector(amount=1), 1.0, 0.0),
    "cd": (DimensionVector(luminous=1), 1.0, 0.0),
    # Derived mechanics, thermo, EM, particle physics
    "Hz": (DimensionVector(time=-1), 1.0, 0.0),
    "N": (DimensionVector(mass=1, length=1, time=-2), 1.0, 0.0),
    "J": (DimensionVector(mass=1, length=2, time=-2), 1.0, 0.0),
    "W": (DimensionVector(mass=1, length=2, time=-3), 1.0, 0.0),
    "Pa": (DimensionVector(mass=1, length=-1, time=-2), 1.0, 0.0),
    "bar": (DimensionVector(mass=1, length=-1, time=-2), 1e5, 0.0),
    "atm": (DimensionVector(mass=1, length=-1, time=-2), 101325.0, 0.0),
    "eV": (DimensionVector(mass=1, length=2, time=-2), 1.602176634e-19, 0.0),
    "barn": (DimensionVector(length=2), 1e-28, 0.0),
    "b": (DimensionVector(length=2), 1e-28, 0.0),
    "c": (DimensionVector(length=1, time=-1), 299792458.0, 0.0),
    "cal": (DimensionVector(mass=1, length=2, time=-2), 4.184, 0.0),
    "erg": (DimensionVector(mass=1, length=2, time=-2), 1e-7, 0.0),
    "L": (DimensionVector(length=3), 1e-3, 0.0),
    "C": (DimensionVector(current=1, time=1), 1.0, 0.0),
    "V": (DimensionVector(mass=1, length=2, time=-3, current=-1), 1.0, 0.0),
    "Ohm": (DimensionVector(mass=1, length=2, time=-3, current=-2), 1.0, 0.0),
    "F": (DimensionVector(mass=-1, length=-2, time=4, current=2), 1.0, 0.0),
    "T": (DimensionVector(mass=1, time=-2, current=-1), 1.0, 0.0),
    "G": (DimensionVector(mass=1, time=-2, current=-1), 1e-4, 0.0),
    "Wb": (DimensionVector(mass=1, length=2, time=-2, current=-1), 1.0, 0.0),
    "H": (DimensionVector(mass=1, length=2, time=-2, current=-2), 1.0, 0.0),
}

_METRIC_PREFIXES: Tuple[Tuple[str, float], ...] = (
    ("T", 1e12),
    ("G", 1e9),
    ("M", 1e6),
    ("k", 1e3),
    ("d", 1e-1),
    ("c", 1e-2),
    ("m", 1e-3),
    ("u", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
    ("f", 1e-15),
)

_PREFIXABLE_UNITS = frozenset(
    {
        "g",
        "m",
        "s",
        "A",
        "K",
        "mol",
        "cd",
        "Hz",
        "N",
        "J",
        "W",
        "Pa",
        "eV",
        "b",
        "barn",
        "V",
        "Ohm",
        "F",
        "T",
        "Wb",
        "H",
        "C",
        "L",
    }
)

_TOKEN_RE = re.compile(r"\s*(\*\*|\^|\*|/|\(|\)|[A-Za-z_%][A-Za-z0-9_%]*|[+-]?\d+)\s*")


def _lookup_atomic_unit(symbol: str) -> Tuple[DimensionVector, float, float]:
    sym = symbol.strip().replace("\u03bc", "u").replace("\u00b5", "u")
    if sym in _UNIT_REGISTRY:
        return _UNIT_REGISTRY[sym]
    for prefix, factor in _METRIC_PREFIXES:
        if sym.startswith(prefix) and len(sym) > len(prefix):
            stem = sym[len(prefix) :]
            if stem in _PREFIXABLE_UNITS and stem in _UNIT_REGISTRY:
                dim, base_scale, offset = _UNIT_REGISTRY[stem]
                if offset != 0.0:
                    raise ValueError(f"Metric prefix '{prefix}' cannot be applied to affine unit '{stem}'.")
                return (dim, base_scale * factor, 0.0)
    raise ValueError(f"Unknown physical unit symbol: {symbol!r}")


def parse_unit(expr: str) -> ParsedUnit:
    """Parse a compound SI/physics unit expression such as ``'kg*m^2/s^2'`` or ``'N/kg'``."""
    raw = str(expr).strip()
    if not raw or raw in ("1", "dimensionless"):
        return ParsedUnit(expression=raw or "1", dimension=DIMENSIONLESS, scale_to_si=1.0, offset_to_si=0.0)

    # Direct atomic shortcut (preserves affine temperature offsets such as degC, degF)
    if re.fullmatch(r"[A-Za-z_%\u03bc\u00b5][A-Za-z0-9_%\u03bc\u00b5]*", raw):
        dim, scale, offset = _lookup_atomic_unit(raw)
        return ParsedUnit(expression=raw, dimension=dim, scale_to_si=scale, offset_to_si=offset)

    # Normalize Unicode middle dot / minus and whitespace-separated factors (`m s^-2` -> `m*s^-2`)
    cleaned = raw.replace("\u00b7", "*").replace("\u2212", "-").replace("**", "^")
    tokens: List[str] = []
    pos = 0
    while pos < len(cleaned):
        if cleaned[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(cleaned, pos)
        if not m:
            raise ValueError(f"Invalid syntax in unit expression {expr!r} near {cleaned[pos:]!r}")
        tok = m.group(1)
        # Insert implicit '*' between adjacent atoms/closing parens (`m s^-2`, `N m`)
        if tokens and tokens[-1] not in ("*", "/", "^", "(") and tok not in ("*", "/", "^", ")"):
            tokens.append("*")
        tokens.append(tok)
        pos = m.end()

    idx = 0

    def parse_expr() -> Tuple[DimensionVector, float]:
        nonlocal idx
        dim, scale = parse_factor()
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            r_dim, r_scale = parse_factor()
            if op == "*":
                dim = dim * r_dim
                scale *= r_scale
            else:
                dim = dim / r_dim
                scale /= r_scale
        return dim, scale

    def parse_factor() -> Tuple[DimensionVector, float]:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"Unexpected end of unit expression {expr!r}")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            dim, scale = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"Unmatched '(' in unit expression {expr!r}")
            idx += 1
        elif tok == "1":
            idx += 1
            dim, scale = DIMENSIONLESS, 1.0
        else:
            idx += 1
            dim, scale, offset = _lookup_atomic_unit(tok)
            if offset != 0.0:
                raise ValueError(
                    f"Affine temperature unit {tok!r} cannot appear inside compound expression {expr!r}; "
                    "use Kelvin ('K') for compound thermal units."
                )

        if idx < len(tokens) and tokens[idx] == "^":
            idx += 1
            if idx >= len(tokens):
                raise ValueError(f"Missing exponent after '^' in unit expression {expr!r}")
            exp_tok = tokens[idx]
            idx += 1
            try:
                exp = int(exp_tok)
            except ValueError as exc:
                raise ValueError(f"Unit exponent must be an integer, got {exp_tok!r} in {expr!r}") from exc
            dim = dim**exp
            scale = scale**exp
        return dim, scale

    dim_res, scale_res = parse_expr()
    if idx != len(tokens):
        raise ValueError(f"Unexpected trailing token {tokens[idx]!r} in unit expression {expr!r}")
    return ParsedUnit(expression=raw, dimension=dim_res, scale_to_si=scale_res, offset_to_si=0.0)


@dataclass(frozen=True)
class PhysicalQuantity:
    """Scalar value paired with a verified physical SI unit."""

    value: float
    unit: ParsedUnit

    @classmethod
    def from_str(cls, value: float, unit_str: str) -> "PhysicalQuantity":
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"PhysicalQuantity value must be finite, got {value!r}")
        return cls(value=v, unit=parse_unit(unit_str))

    def to(self, target_unit: str) -> "PhysicalQuantity":
        dst = parse_unit(target_unit)
        if not self.unit.is_compatible_with(dst):
            raise DimensionalConsistencyError(
                f"Cannot convert from {self.unit.expression!r} ({self.unit.dimension.format_si()}) "
                f"to incompatible unit {dst.expression!r} ({dst.dimension.format_si()})."
            )
        si_val = self.unit.to_si(self.value)
        return PhysicalQuantity(value=dst.from_si(si_val), unit=dst)

    def __add__(self, other: "PhysicalQuantity") -> "PhysicalQuantity":
        if not self.unit.is_compatible_with(other.unit):
            raise DimensionalConsistencyError(
                f"Cannot add incompatible dimensions: {self.unit.expression!r} "
                f"({self.unit.dimension.format_si()}) + {other.unit.expression!r} "
                f"({other.unit.dimension.format_si()})."
            )
        if self.unit.offset_to_si != 0.0 or other.unit.offset_to_si != 0.0:
            raise DimensionalConsistencyError(
                "Direct addition of affine temperature units is ambiguous; convert to Kelvin ('K') first."
            )
        si_sum = self.unit.to_si(self.value) + other.unit.to_si(other.value)
        return PhysicalQuantity(value=self.unit.from_si(si_sum), unit=self.unit)

    def __mul__(self, other: "PhysicalQuantity") -> "PhysicalQuantity":
        dim = self.unit.dimension * other.unit.dimension
        si_prod = self.unit.to_si(self.value) * other.unit.to_si(other.value)
        return PhysicalQuantity(
            value=si_prod,
            unit=ParsedUnit(expression=dim.format_si(), dimension=dim, scale_to_si=1.0),
        )

    def __truediv__(self, other: "PhysicalQuantity") -> "PhysicalQuantity":
        denom = other.unit.to_si(other.value)
        if abs(denom) <= 1e-300:
            raise ZeroDivisionError("Division by zero physical quantity")
        dim = self.unit.dimension / other.unit.dimension
        si_quot = self.unit.to_si(self.value) / denom
        return PhysicalQuantity(
            value=si_quot,
            unit=ParsedUnit(expression=dim.format_si(), dimension=dim, scale_to_si=1.0),
        )


def check_equation_dimensions(lhs_unit: str, rhs_unit: str, *, raise_on_mismatch: bool = True) -> bool:
    """Check whether two physical unit expressions share identical SI base dimensions."""
    lhs = parse_unit(lhs_unit)
    rhs = parse_unit(rhs_unit)
    compatible = lhs.is_compatible_with(rhs)
    if not compatible and raise_on_mismatch:
        raise DimensionalConsistencyError(
            f"Dimensional mismatch: LHS {lhs_unit!r} ({lhs.dimension.format_si()}) != "
            f"RHS {rhs_unit!r} ({rhs.dimension.format_si()})."
        )
    return compatible


@dataclass(frozen=True)
class DimensionlessGroup:
    """One Buckingham-Pi dimensionless group `Pi = prod_i x_i^{p_i}` with exact integer exponents."""

    name: str
    exponents: Dict[str, int]
    formula: str
    verified_dimensionless: bool

    def evaluate(self, df: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Compute this dimensionless group across rows of ``df`` (strictly positive inputs for negative powers)."""
        result = np.ones(len(df), dtype=float)
        for col, exp in self.exponents.items():
            if col not in df.columns:
                raise KeyError(f"Column {col!r} required for Buckingham-Pi group {self.name!r} not found.")
            vals = df[col].to_numpy(dtype=float)
            if exp < 0 and np.any(np.abs(vals) <= 1e-300):
                raise ValueError(f"Column {col!r} contains zero value(s) with negative exponent {exp}.")
            result = np.asarray(result * np.power(vals, exp), dtype=float)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "exponents": dict(self.exponents),
            "formula": self.formula,
            "verified_dimensionless": self.verified_dimensionless,
        }


def _rational_nullspace(matrix: List[List[int]]) -> List[List[int]]:
    """Compute an exact integer basis for the right nullspace `{x : A x = 0}` using exact Fraction RREF."""
    if not matrix or not matrix[0]:
        return []
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    A: List[List[Fraction]] = [[Fraction(v) for v in row] for row in matrix]

    pivot_cols: List[int] = []
    row_idx = 0
    for col in range(n_cols):
        if row_idx >= n_rows:
            break
        pivot_row: Optional[int] = None
        for r in range(row_idx, n_rows):
            if A[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            continue
        A[row_idx], A[pivot_row] = A[pivot_row], A[row_idx]
        pv = A[row_idx][col]
        A[row_idx] = [val / pv for val in A[row_idx]]
        for r in range(n_rows):
            if r != row_idx and A[r][col] != 0:
                factor = A[r][col]
                A[r] = [A[r][c] - factor * A[row_idx][c] for c in range(n_cols)]
        pivot_cols.append(col)
        row_idx += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis: List[List[int]] = []

    for free_c in free_cols:
        vec = [Fraction(0) for _ in range(n_cols)]
        vec[free_c] = Fraction(1)
        for p_row, p_col in enumerate(pivot_cols):
            vec[p_col] = -A[p_row][free_c]

        # Clear denominators using LCM and divide by GCD for canonical minimal integer exponents
        lcm_den = 1
        for frac in vec:
            lcm_den = math.lcm(lcm_den, frac.denominator)
        int_vec = [int(frac * lcm_den) for frac in vec]
        gcd_num = 0
        for val in int_vec:
            gcd_num = math.gcd(gcd_num, abs(val))
        if gcd_num > 1:
            int_vec = [val // gcd_num for val in int_vec]
        # Canonical sign: first non-zero exponent positive
        for val in int_vec:
            if val != 0:
                if val < 0:
                    int_vec = [-x for x in int_vec]
                break
        basis.append(int_vec)

    return basis


def _format_pi_formula(exponents: Mapping[str, int]) -> str:
    num_parts: List[str] = []
    den_parts: List[str] = []
    for var, exp in exponents.items():
        if exp > 0:
            num_parts.append(var if exp == 1 else f"{var}^{exp}")
        elif exp < 0:
            pos = -exp
            den_parts.append(var if pos == 1 else f"{var}^{pos}")
    num = "*".join(num_parts) if num_parts else "1"
    if not den_parts:
        return num
    den = "*".join(den_parts)
    if len(den_parts) > 1:
        den = f"({den})"
    return f"{num}/{den}"


def buckingham_pi_groups(variable_units: Mapping[str, str]) -> List[DimensionlessGroup]:
    """Compute a complete basis of Buckingham-Pi dimensionless groups from variable SI units.

    Example
    -------
    >>> groups = buckingham_pi_groups({"rho": "kg/m^3", "v": "m/s", "L": "m", "mu": "Pa*s"})
    >>> groups[0].verified_dimensionless
    True
    """
    if not variable_units:
        return []
    var_names = list(variable_units.keys())
    parsed = [parse_unit(variable_units[name]) for name in var_names]

    # Build 7 x k dimensional matrix
    dim_matrix: List[List[int]] = [
        [p.dimension.as_tuple()[row_i] for p in parsed] for row_i in range(7)
    ]
    null_basis = _rational_nullspace(dim_matrix)

    groups: List[DimensionlessGroup] = []
    for idx, vec in enumerate(null_basis, start=1):
        exps: Dict[str, int] = {
            var_names[c]: int(vec[c]) for c in range(len(var_names)) if vec[c] != 0
        }
        # Formal self-check: multiply SI dimensions raised to their exponents -> must equal (0,0,0,0,0,0,0)
        acc = DIMENSIONLESS
        for c, exp in enumerate(vec):
            if exp != 0:
                acc = acc * (parsed[c].dimension**exp)
        groups.append(
            DimensionlessGroup(
                name=f"pi_{idx}",
                exponents=exps,
                formula=_format_pi_formula(exps),
                verified_dimensionless=acc.is_dimensionless,
            )
        )
    return groups


@dataclass
class DimensionalContract:
    """Declarative SI unit and physical-bound contract for scientific DataFrames."""

    column_units: Dict[str, str]
    expected_equations: List[Tuple[str, str]] = field(default_factory=list)
    non_negative_columns: List[str] = field(default_factory=list)
    strictly_positive_columns: List[str] = field(default_factory=list)
    require_finite: bool = True

    def parsed_units(self) -> Dict[str, ParsedUnit]:
        return {col: parse_unit(u) for col, u in self.column_units.items()}

    def validate(self, df: pd.DataFrame, *, raise_on_error: bool = False) -> Dict[str, Any]:
        """Validate unit parseability, dimensional homogeneity equations, finiteness, and physical sign bounds."""
        violations: List[Dict[str, Any]] = []
        parsed: Dict[str, ParsedUnit] = {}

        for col, unit_str in self.column_units.items():
            try:
                parsed[col] = parse_unit(unit_str)
            except ValueError as exc:
                violations.append({"column": col, "rule": "invalid_unit", "message": str(exc)})
                continue
            if col not in df.columns:
                violations.append(
                    {"column": col, "rule": "missing_column", "message": f"Required physical column {col!r} missing."}
                )
                continue
            vals = np.asarray(pd.to_numeric(df[col], errors="coerce"), dtype=float)
            if self.require_finite and not bool(np.isfinite(vals).all()):
                bad_cnt = int(np.sum(~np.isfinite(vals)))
                violations.append(
                    {
                        "column": col,
                        "rule": "non_finite",
                        "message": f"Column {col!r} contains {bad_cnt} non-finite (NaN/Inf) value(s).",
                        "count": bad_cnt,
                    }
                )
            finite_vals = vals[np.isfinite(vals)]
            if col in self.non_negative_columns and finite_vals.size > 0 and bool(np.any(finite_vals < 0.0)):
                bad_cnt = int(np.sum(finite_vals < 0.0))
                violations.append(
                    {
                        "column": col,
                        "rule": "non_negative",
                        "message": f"Physical quantity {col!r} has {bad_cnt} negative value(s).",
                        "count": bad_cnt,
                    }
                )
            if col in self.strictly_positive_columns and finite_vals.size > 0 and bool(np.any(finite_vals <= 0.0)):
                bad_cnt = int(np.sum(finite_vals <= 0.0))
                violations.append(
                    {
                        "column": col,
                        "rule": "strictly_positive",
                        "message": f"Physical quantity {col!r} has {bad_cnt} non-positive value(s).",
                        "count": bad_cnt,
                    }
                )
            # Absolute temperature physical floor check (K >= 0)
            if parsed[col].dimension == DimensionVector(temperature=1) and finite_vals.size > 0:
                kelvin = parsed[col].convert_array_to_si(finite_vals)
                if bool(np.any(kelvin < 0.0)):
                    bad_cnt = int(np.sum(kelvin < 0.0))
                    violations.append(
                        {
                            "column": col,
                            "rule": "below_absolute_zero",
                            "message": f"Temperature column {col!r} has {bad_cnt} value(s) below 0 K.",
                            "count": bad_cnt,
                        }
                    )

        for lhs_expr, rhs_expr in self.expected_equations:
            try:
                ok = check_equation_dimensions(lhs_expr, rhs_expr, raise_on_mismatch=False)
                if not ok:
                    violations.append(
                        {
                            "column": "*",
                            "rule": "dimensional_mismatch",
                            "message": f"Equation dimensional mismatch: {lhs_expr!r} vs {rhs_expr!r}.",
                        }
                    )
            except ValueError as exc:
                violations.append(
                    {"column": "*", "rule": "invalid_equation_unit", "message": str(exc)}
                )

        passed = len(violations) == 0
        report: Dict[str, Any] = {
            "passed": passed,
            "n_rows": int(len(df)),
            "n_columns_checked": len(self.column_units),
            "units": {col: p.to_dict() for col, p in parsed.items()},
            "violations": violations,
            "lean_theorem_ref": "AcdsoFormal.Physics.dim_div_self",
        }
        if not passed and raise_on_error:
            summary = "; ".join(str(v["message"]) for v in violations[:5])
            raise DimensionalConsistencyError(f"DimensionalContract failed: {summary}")
        return report

    def convert_to_si(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with all registered columns converted to canonical SI base units."""
        out = df.copy()
        for col, parsed in self.parsed_units().items():
            if col in out.columns:
                vals = np.asarray(pd.to_numeric(out[col], errors="coerce"), dtype=float)
                out[col] = parsed.convert_array_to_si(vals)
        return out

    def pi_groups(self, columns: Optional[Sequence[str]] = None) -> List[DimensionlessGroup]:
        """Derive Buckingham-Pi dimensionless groups from the contract's columns."""
        subset = (
            {c: self.column_units[c] for c in columns if c in self.column_units}
            if columns is not None
            else dict(self.column_units)
        )
        return buckingham_pi_groups(subset)

    def build_pi_features(
        self, df: pd.DataFrame, columns: Optional[Sequence[str]] = None, *, convert_si_first: bool = True
    ) -> Tuple[pd.DataFrame, List[DimensionlessGroup]]:
        """Compute a DataFrame of Buckingham-Pi dimensionless features from ``df``."""
        work_df = self.convert_to_si(df) if convert_si_first else df
        groups = self.pi_groups(columns=columns)
        data: Dict[str, np.ndarray[Any, Any]] = {}
        for grp in groups:
            data[grp.name] = grp.evaluate(work_df)
        return pd.DataFrame(data, index=df.index), groups


def convert_dataframe_to_si(df: pd.DataFrame, column_units: Mapping[str, str]) -> pd.DataFrame:
    """Convenience helper converting specified DataFrame columns to canonical SI units."""
    return DimensionalContract(column_units=dict(column_units)).convert_to_si(df)
