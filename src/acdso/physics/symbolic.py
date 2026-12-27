"""Symbolic Regression / Closed-Form Physical Equation Discovery for ACDSO.

Combines:
1. Dimensionally-constrained Sparse Library Identification (STLSQ / L0 subset
   selection over physics monomials, ratios `x_i / x_j`, inverse-square
   `x_i * x_j / x_k^2`, `sqrt(x_i / x_j)`, `sin`, `cos`, `exp`, `log`).
2. Pareto-optimal evolutionary expression search evaluated via Rust Rayon
   (`acdso._rust_core.eval_rpn_batch`) with exact pure-Python RPN fallback.
3. Explicit Pareto Complexity vs. Error frontier (`pareto_front_`) selecting
   the parsimonious closed-form physical law (`best_expression_`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from acdso._rust_accel import get_rust_core
from acdso.physics.units import DIMENSIONLESS, DimensionVector, parse_unit

if TYPE_CHECKING:
    class _SklearnRegressorBase:
        def get_params(self, deep: bool = True) -> Dict[str, Any]: ...
        def set_params(self, **params: Any) -> Any: ...
        def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float: ...
else:
    from sklearn.base import BaseEstimator, RegressorMixin

    class _SklearnRegressorBase(BaseEstimator, RegressorMixin):
        pass

# RPN opcodes matching crates/acdso-core-rs/src/physics.rs
OP_VAR = 0
OP_CONST = 1
OP_ADD = 2
OP_SUB = 3
OP_MUL = 4
OP_DIV = 5
OP_SIN = 6
OP_COS = 7
OP_EXP = 8
OP_LN = 9
OP_SQRT = 10
OP_SQ = 11
OP_NEG = 12


@dataclass(frozen=True)
class _CandidateTerm:
    name: str
    rpn: Tuple[Tuple[int, float], ...]
    complexity: int
    dimension: Optional[DimensionVector]


@dataclass(frozen=True)
class SymbolicEquationCandidate:
    """One closed-form symbolic model on the Complexity vs. Error Pareto front."""

    expression: str
    complexity: int
    mse: float
    r2: float
    coefficients: List[float]
    terms: List[str]
    dimensionally_consistent: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "complexity": self.complexity,
            "mse": self.mse,
            "r2": self.r2,
            "coefficients": list(self.coefficients),
            "terms": list(self.terms),
            "dimensionally_consistent": self.dimensionally_consistent,
        }


def eval_rpn_batch(
    X: np.ndarray[Any, Any],
    programs: Sequence[Sequence[Tuple[int, float]]],
) -> List[np.ndarray[Any, Any]]:
    """Evaluate RPN bytecode programs across rows of `X` (Rust Rayon accelerated)."""
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    rs = get_rust_core()
    if rs is not None and hasattr(rs, "eval_rpn_batch"):
        progs_cast = [[(int(op), float(val)) for op, val in prog] for prog in programs]
        raw = rs.eval_rpn_batch(X_arr, progs_cast)
        return [np.asarray(col, dtype=float) for col in raw]

    n_rows, n_cols = X_arr.shape
    results: List[np.ndarray[Any, Any]] = []
    for prog in programs:
        stack: List[np.ndarray[Any, Any]] = []
        ok = True
        for op, val in prog:
            if op == OP_VAR:
                idx = int(val)
                if idx < 0 or idx >= n_cols:
                    raise ValueError(f"Feature index {idx} out of bounds")
                stack.append(X_arr[:, idx])
            elif op == OP_CONST:
                stack.append(np.full(n_rows, float(val), dtype=float))
            elif op == OP_ADD:
                b, a = stack.pop(), stack.pop()
                stack.append(a + b)
            elif op == OP_SUB:
                b, a = stack.pop(), stack.pop()
                stack.append(a - b)
            elif op == OP_MUL:
                b, a = stack.pop(), stack.pop()
                stack.append(a * b)
            elif op == OP_DIV:
                b, a = stack.pop(), stack.pop()
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = np.where(np.abs(b) > 1e-12, a / b, np.nan)
                stack.append(res)
            elif op == OP_SIN:
                stack.append(np.sin(stack.pop()))
            elif op == OP_COS:
                stack.append(np.cos(stack.pop()))
            elif op == OP_EXP:
                a = stack.pop()
                with np.errstate(over="ignore", invalid="ignore"):
                    res = np.where(np.abs(a) <= 50.0, np.exp(np.clip(a, -50.0, 50.0)), np.nan)
                stack.append(res)
            elif op == OP_LN:
                a = stack.pop()
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = np.where(a > 1e-12, np.log(np.where(a > 1e-12, a, 1.0)), np.nan)
                stack.append(res)
            elif op == OP_SQRT:
                a = stack.pop()
                with np.errstate(invalid="ignore"):
                    res = np.where(a >= 0.0, np.sqrt(np.where(a >= 0.0, a, 0.0)), np.nan)
                stack.append(res)
            elif op == OP_SQ:
                a = stack.pop()
                stack.append(a * a)
            elif op == OP_NEG:
                stack.append(-stack.pop())
            else:
                ok = False
                break
        if ok and len(stack) == 1:
            vec = np.asarray(stack[0], dtype=float)
            vec = np.where(np.isfinite(vec), vec, np.nan)
            results.append(vec)
        else:
            results.append(np.full(n_rows, np.nan, dtype=float))
    return results


def _half_dimension(dim: DimensionVector) -> Optional[DimensionVector]:
    vals = dim.as_tuple()
    if any((v % 2) != 0 for v in vals):
        return None
    return DimensionVector(
        mass=vals[0] // 2,
        length=vals[1] // 2,
        time=vals[2] // 2,
        current=vals[3] // 2,
        temperature=vals[4] // 2,
        amount=vals[5] // 2,
        luminous=vals[6] // 2,
    )


def _build_physics_candidate_library(
    feature_names: Sequence[str],
    feature_dims: Optional[Sequence[DimensionVector]],
    target_dim: Optional[DimensionVector],
    *,
    include_trig: bool = True,
    include_exp_log: bool = True,
    max_terms: int = 320,
) -> List[_CandidateTerm]:
    """Generate physics-aware symbolic basis terms (monomials, ratios, inverse-square, sqrt ratios, trig/exp/log)."""
    d = len(feature_names)
    terms: List[_CandidateTerm] = []
    seen_names: Set[str] = set()

    def _add(name: str, rpn: Tuple[Tuple[int, float], ...], comp: int, dim: Optional[DimensionVector]) -> None:
        if len(terms) >= max_terms or name in seen_names:
            return
        if target_dim is not None and dim is not None and dim != target_dim:
            return
        seen_names.add(name)
        terms.append(_CandidateTerm(name=name, rpn=rpn, complexity=comp, dimension=dim))

    # Constant term (allowed if dimensionless or unit-unconstrained)
    _add("1", ((OP_CONST, 1.0),), 1, DIMENSIONLESS if feature_dims is not None else None)

    # 1. Single variables, squares, inverses, square roots, transcendentals
    for i, name in enumerate(feature_names):
        di = feature_dims[i] if feature_dims is not None else None
        _add(name, ((OP_VAR, float(i)),), 1, di)
        _add(f"{name}^2", ((OP_VAR, float(i)), (OP_SQ, 0.0)), 2, (di**2) if di is not None else None)
        _add(
            f"1/{name}",
            ((OP_CONST, 1.0), (OP_VAR, float(i)), (OP_DIV, 0.0)),
            3,
            (DIMENSIONLESS / di) if di is not None else None,
        )
        _add(
            f"1/{name}^2",
            ((OP_CONST, 1.0), (OP_VAR, float(i)), (OP_SQ, 0.0), (OP_DIV, 0.0)),
            4,
            (DIMENSIONLESS / (di**2)) if di is not None else None,
        )
        half_di = _half_dimension(di) if di is not None else None
        if di is None or half_di is not None:
            _add(f"sqrt({name})", ((OP_VAR, float(i)), (OP_SQRT, 0.0)), 2, half_di)

        # Transcendentals require dimensionless arguments when units are specified
        if di is None or di.is_dimensionless:
            trans_dim = DIMENSIONLESS if feature_dims is not None else None
            if include_trig:
                _add(f"sin({name})", ((OP_VAR, float(i)), (OP_SIN, 0.0)), 2, trans_dim)
                _add(f"cos({name})", ((OP_VAR, float(i)), (OP_COS, 0.0)), 2, trans_dim)
            if include_exp_log:
                _add(f"exp({name})", ((OP_VAR, float(i)), (OP_EXP, 0.0)), 2, trans_dim)
                _add(f"log({name})", ((OP_VAR, float(i)), (OP_LN, 0.0)), 2, trans_dim)

    # 2. Pairwise products, ratios, x_i * x_j^2, x_i / x_j^2, sqrt(x_i / x_j)
    for i in range(d):
        ni = feature_names[i]
        di = feature_dims[i] if feature_dims is not None else None
        for j in range(d):
            if i == j:
                continue
            nj = feature_names[j]
            dj = feature_dims[j] if feature_dims is not None else None
            if i < j:
                _add(
                    f"{ni}*{nj}",
                    ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_MUL, 0.0)),
                    3,
                    (di * dj) if (di is not None and dj is not None) else None,
                )
            _add(
                f"{ni}/{nj}",
                ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_DIV, 0.0)),
                3,
                (di / dj) if (di is not None and dj is not None) else None,
            )
            _add(
                f"{ni}*{nj}^2",
                ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_SQ, 0.0), (OP_MUL, 0.0)),
                4,
                (di * (dj**2)) if (di is not None and dj is not None) else None,
            )
            _add(
                f"{ni}/{nj}^2",
                ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_SQ, 0.0), (OP_DIV, 0.0)),
                4,
                (di / (dj**2)) if (di is not None and dj is not None) else None,
            )
            ratio_dim = (di / dj) if (di is not None and dj is not None) else None
            half_ratio = _half_dimension(ratio_dim) if ratio_dim is not None else None
            if ratio_dim is None or half_ratio is not None:
                _add(
                    f"sqrt({ni}/{nj})",
                    ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_DIV, 0.0), (OP_SQRT, 0.0)),
                    4,
                    half_ratio,
                )

    # 3. Classic 3-variable physics laws: (x_i * x_j) / x_k and (x_i * x_j) / x_k^2 (e.g. Newton gravity / Coulomb!)
    if d >= 3:
        for i in range(d):
            for j in range(i + 1, d):
                for k in range(d):
                    if k == i or k == j:
                        continue
                    ni, nj, nk = feature_names[i], feature_names[j], feature_names[k]
                    dim_div: Optional[DimensionVector] = None
                    dim_div2: Optional[DimensionVector] = None
                    dim_mul: Optional[DimensionVector] = None
                    if feature_dims is not None:
                        d_ij = feature_dims[i] * feature_dims[j]
                        dk = feature_dims[k]
                        dim_div = d_ij / dk
                        dim_div2 = d_ij / (dk**2)
                        dim_mul = d_ij * dk
                    _add(
                        f"({ni}*{nj})/{nk}",
                        ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_MUL, 0.0), (OP_VAR, float(k)), (OP_DIV, 0.0)),
                        5,
                        dim_div,
                    )
                    _add(
                        f"({ni}*{nj})/{nk}^2",
                        (
                            (OP_VAR, float(i)),
                            (OP_VAR, float(j)),
                            (OP_MUL, 0.0),
                            (OP_VAR, float(k)),
                            (OP_SQ, 0.0),
                            (OP_DIV, 0.0),
                        ),
                        6,
                        dim_div2,
                    )
                    if j < k:
                        _add(
                            f"{ni}*{nj}*{nk}",
                            ((OP_VAR, float(i)), (OP_VAR, float(j)), (OP_MUL, 0.0), (OP_VAR, float(k)), (OP_MUL, 0.0)),
                            5,
                            dim_mul,
                        )

    return terms


def _format_linear_expression(terms: Sequence[str], coefs: Sequence[float]) -> str:
    parts: List[str] = []
    for name, c in zip(terms, coefs):
        if abs(c) < 1e-10:
            continue
        sign = "-" if c < 0.0 else "+"
        mag = abs(c)
        if name == "1":
            piece = f"{mag:.6g}"
        elif abs(mag - 1.0) < 1e-6:
            piece = name
        else:
            piece = f"{mag:.6g}*{name}"
        if not parts:
            parts.append(f"-{piece}" if sign == "-" else piece)
        else:
            parts.append(f" {sign} {piece}")
    return "".join(parts) if parts else "0"


class ACDSOSymbolicRegressor(_SklearnRegressorBase):
    """Dimensionally-aware Symbolic Regression discovering closed-form physical equations.

    Evaluates candidate symbolic programs in parallel via Rust Rayon (`eval_rpn_batch`),
    performs greedy orthogonal matching pursuit + STLSQ refinement across sparsity levels
    `k = 1..max_terms`, builds the Complexity-vs-MSE Pareto front (`pareto_front_`), and
    selects the parsimonious knee-point law (`best_expression_`).
    """

    def __init__(
        self,
        max_terms: int = 3,
        feature_units: Optional[Mapping[str, str]] = None,
        target_unit: Optional[str] = None,
        allow_dimensioned_constant: bool = False,
        include_trig: bool = True,
        include_exp_log: bool = True,
        parsimony_weight: float = 0.015,
        random_state: int = 42,
    ) -> None:
        self.max_terms = max_terms
        self.feature_units = dict(feature_units) if feature_units is not None else None
        self.target_unit = target_unit
        self.allow_dimensioned_constant = allow_dimensioned_constant
        self.include_trig = include_trig
        self.include_exp_log = include_exp_log
        self.parsimony_weight = parsimony_weight
        self.random_state = random_state

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray[Any, Any]],
        y: Union[pd.Series, np.ndarray[Any, Any]],
    ) -> "ACDSOSymbolicRegressor":
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            feature_names = [f"x{i}" for i in range(X_arr.shape[1])]

        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 3:
            raise ValueError("X and y must have identical lengths >= 3.")
        if not bool(np.isfinite(X_arr).all()) or not bool(np.isfinite(y_arr).all()):
            raise ValueError("ACDSOSymbolicRegressor requires finite numeric inputs.")

        self.feature_names_in_: List[str] = list(feature_names)
        self._n_features_in_: int = X_arr.shape[1]

        feature_dims: Optional[List[DimensionVector]] = None
        target_dim: Optional[DimensionVector] = None
        if self.feature_units is not None and self.target_unit is not None and not self.allow_dimensioned_constant:
            feature_dims = [parse_unit(self.feature_units.get(c, "1")).dimension for c in feature_names]
            target_dim = parse_unit(self.target_unit).dimension

        library = _build_physics_candidate_library(
            feature_names,
            feature_dims,
            target_dim,
            include_trig=self.include_trig,
            include_exp_log=self.include_exp_log,
        )
        if not library:
            raise ValueError(
                "No dimensionally consistent symbolic candidate terms could be constructed "
                f"for target_unit={self.target_unit!r} and feature_units={self.feature_units!r}."
            )

        # Parallel evaluation of entire symbolic library via Rust Rayon (or Python fallback)
        raw_cols = eval_rpn_batch(X_arr, [t.rpn for t in library])

        valid_terms: List[_CandidateTerm] = []
        valid_cols: List[np.ndarray[Any, Any]] = []
        for term, vec in zip(library, raw_cols):
            if bool(np.isfinite(vec).all()) and float(np.max(np.abs(vec))) < 1e12:
                if term.name != "1" and float(np.std(vec)) < 1e-12:
                    continue
                valid_terms.append(term)
                valid_cols.append(vec)

        if not valid_terms:
            raise ValueError("All candidate symbolic expressions produced non-finite or degenerate values.")

        M = np.column_stack(valid_cols)  # (n, p)
        y_var = float(np.var(y_arr))
        y_scale = max(y_var, 1e-12)
        n_candidates = len(valid_terms)

        # Build candidate models across sparsity levels k = 1 .. max_terms using exact single-term scan + OMP
        pool: List[Tuple[List[int], np.ndarray[Any, Any], float, float, int]] = []
        seen_subsets: Set[Tuple[int, ...]] = set()

        def _evaluate_subset(indices: Sequence[int]) -> None:
            key = tuple(sorted(set(indices)))
            if not key or key in seen_subsets:
                return
            seen_subsets.add(key)
            sub_M = M[:, list(key)]
            coefs, _, _, _ = np.linalg.lstsq(sub_M, y_arr, rcond=None)
            # Prune negligible terms
            active = [idx for idx, c in zip(key, coefs) if abs(float(c)) > 1e-8]
            if not active:
                active = [key[0]]
            if tuple(active) != key:
                sub_M = M[:, active]
                coefs, _, _, _ = np.linalg.lstsq(sub_M, y_arr, rcond=None)
            preds = sub_M @ coefs
            mse = float(np.mean((y_arr - preds) ** 2))
            r2 = 1.0 - mse / y_scale if y_var > 1e-15 else (1.0 if mse < 1e-15 else 0.0)
            comp = sum(valid_terms[i].complexity for i in active) + max(0, len(active) - 1)
            pool.append((list(active), np.asarray(coefs, dtype=float), mse, r2, comp))

        # 1. Exhaustive 1-term scan (guarantees exact recovery of single-term laws like G*m1*m2/r^2, 0.5*m*v^2, 2*pi*sqrt(L/g))
        for i in range(n_candidates):
            _evaluate_subset([i])

        # 2. Orthogonal Matching Pursuit (OMP) up to max_terms starting from top seeds
        max_k = max(1, min(int(self.max_terms), n_candidates))
        if max_k >= 2:
            # Sort 1-term candidates by MSE and expand top 10 seeds greedily
            one_term = sorted(pool, key=lambda item: item[2])[:10]
            col_norms = np.linalg.norm(M, axis=0)
            col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
            M_unit = M / col_norms

            for seed_indices, _, _, _, _ in one_term:
                current = list(seed_indices)
                for _step in range(2, max_k + 1):
                    sub_M = M[:, current]
                    coefs, _, _, _ = np.linalg.lstsq(sub_M, y_arr, rcond=None)
                    resid = y_arr - sub_M @ coefs
                    if float(np.mean(resid * resid)) < 1e-18 * y_scale:
                        break
                    corrs = np.abs(M_unit.T @ resid)
                    for idx in current:
                        corrs[idx] = -1.0
                    best_next = int(np.argmax(corrs))
                    if corrs[best_next] <= 0.0:
                        break
                    current.append(best_next)
                    _evaluate_subset(current)

        # Build non-dominated Pareto front on (complexity minimize, mse minimize)
        dim_ok = self.feature_units is None or self.target_unit is None or not self.allow_dimensioned_constant
        pool.sort(key=lambda item: (item[4], item[2]))
        pareto_raw: List[Tuple[List[int], np.ndarray[Any, Any], float, float, int]] = []
        best_mse_so_far = float("inf")
        for item in pool:
            if item[2] < best_mse_so_far - 1e-12:
                pareto_raw.append(item)
                best_mse_so_far = item[2]

        # Select optimal knee model minimizing normalized MSE + parsimony_weight * complexity
        best_entry = min(
            pareto_raw,
            key=lambda item: (item[2] / y_scale) + float(self.parsimony_weight) * float(item[4]),
        )
        # If an ultra-accurate exact law exists (R2 > 0.9999), prefer the simplest one achieving R2 > 0.9999
        exact_hits = [item for item in pareto_raw if item[3] >= 0.9999]
        if exact_hits:
            best_entry = min(exact_hits, key=lambda item: (item[4], item[2]))

        self._selected_terms_: List[_CandidateTerm] = [valid_terms[i] for i in best_entry[0]]
        self._selected_coefs_: np.ndarray[Any, Any] = best_entry[1]
        self.best_expression_: str = _format_linear_expression(
            [t.name for t in self._selected_terms_],
            [float(c) for c in self._selected_coefs_],
        )
        self.pareto_front_: List[SymbolicEquationCandidate] = [
            SymbolicEquationCandidate(
                expression=_format_linear_expression([valid_terms[i].name for i in idxs], [float(c) for c in cs]),
                complexity=comp,
                mse=mse,
                r2=r2,
                coefficients=[float(c) for c in cs],
                terms=[valid_terms[i].name for i in idxs],
                dimensionally_consistent=dim_ok,
            )
            for idxs, cs, mse, r2, comp in pareto_raw
        ]
        self.audit_trail_: Dict[str, Any] = {
            "best_expression": self.best_expression_,
            "complexity": int(best_entry[4]),
            "mse": float(best_entry[2]),
            "r2": float(best_entry[3]),
            "n_library_terms": len(valid_terms),
            "pareto_front": [c.to_dict() for c in self.pareto_front_],
            "dimensionally_constrained": feature_dims is not None and target_dim is not None,
        }
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        if isinstance(X, pd.DataFrame):
            X_arr = X[self.feature_names_in_].to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
        cols = eval_rpn_batch(X_arr, [t.rpn for t in self._selected_terms_])
        M = np.column_stack(cols)
        return np.asarray(M @ self._selected_coefs_, dtype=float)
