# env/observations.py
"""
Rich observation builder.

build_observation(data)  → human-readable dict (used by HTTP server & LLM agents)
build_table_observation(df) → rich dict for one DataFrame
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Canonical sets used for category-noise detection
CANONICAL_VALUES: dict[str, set] = {
    "gender":     {"Male", "Female"},
    "department": {"HR", "Tech", "Sales", "Finance", "Legal"},
    "region":     {"North", "South", "East", "West"},
    "category":   {"Electronics", "Clothing", "Food"},
    "city":       {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"},
}


# ── Internal helpers ─────────────────────────────────────────────────────────

def _sanitize(val: Any) -> Any:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    # pandas NA / NaT
    try:
        if val is pd.NA or val is pd.NaT:
            return None
    except Exception:
        pass
    return val


def _sanitize_records(records: list[dict]) -> list[dict]:
    return [{k: _sanitize(v) for k, v in row.items()} for row in records]


def _infer_intended_dtype(series: pd.Series) -> str:
    """Guess the 'correct' dtype from a column that may contain type errors."""
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return str(series.dtype)
    # Try numeric
    try:
        pd.to_numeric(non_null)
        return "int64"
    except (ValueError, TypeError):
        pass
    # Try datetime
    try:
        pd.to_datetime(non_null, format="mixed", dayfirst=False, errors="raise")
        return "datetime64[ns]"
    except Exception:
        pass
    return "object"


def _outlier_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return 0
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr    = q3 - q1
    return int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum())


def _category_noise_frac(series: pd.Series, col: str) -> float:
    canonical = CANONICAL_VALUES.get(col)
    if canonical is None:
        return 0.0
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0.0
    return float(1.0 - non_null.isin(canonical).mean())


def _non_canonical_samples(series: pd.Series, col: str, n: int = 5) -> list[str]:
    canonical = CANONICAL_VALUES.get(col)
    if canonical is None:
        return []
    non_null = series.dropna()
    noisy    = non_null[~non_null.isin(canonical)]
    return noisy.astype(str).unique().tolist()[:n]


# ── Public builders ───────────────────────────────────────────────────────────

def build_table_observation(df: pd.DataFrame) -> dict:
    """Build a rich observation dict for a single DataFrame."""
    n_rows, _ = df.shape

    dtypes    = df.dtypes.astype(str).to_dict()
    inferred  = {col: _infer_intended_dtype(df[col]) for col in df.columns}

    def _mismatch(col: str) -> bool:
        a, b = dtypes[col], inferred[col]
        if a == b:
            return False
        # int32/int64 confusion is not a real mismatch
        if "int" in a and "int" in b:
            return False
        if "float" in a and "float" in b:
            return False
        return True

    dtype_mismatches = {col: _mismatch(col) for col in df.columns}

    missing_per   = df.isnull().sum().to_dict()
    missing_fracs = {
        col: round(missing_per[col] / n_rows, 4) if n_rows > 0 else 0.0
        for col in df.columns
    }

    dup_count = int(df.duplicated().sum())

    outlier_counts: dict[str, int] = {}
    for col in df.columns:
        oc = _outlier_count(df[col])
        if oc > 0:
            outlier_counts[col] = oc

    unique_counts = {col: int(df[col].nunique(dropna=True)) for col in df.columns}

    # Value counts for categorical columns (top-5)
    value_counts: dict[str, dict] = {}
    for col in df.select_dtypes(include="object").columns:
        vc = df[col].value_counts(dropna=True).head(5)
        value_counts[col] = {str(k): int(v) for k, v in vc.items()}

    # Category noise
    cat_noise_fracs:   dict[str, float]     = {}
    non_canonical_map: dict[str, list[str]] = {}
    for col in df.select_dtypes(include="object").columns:
        nf = _category_noise_frac(df[col], col)
        if nf > 0:
            cat_noise_fracs[col]   = round(nf, 4)
            non_canonical_map[col] = _non_canonical_samples(df[col], col)

    return {
        "shape":                  list(df.shape),
        "columns":                list(df.columns),
        "dtypes":                 dtypes,
        "inferred_dtypes":        inferred,
        "dtype_mismatches":       dtype_mismatches,
        "missing_per_column":     {k: int(v) for k, v in missing_per.items()},
        "missing_fracs":          missing_fracs,
        "total_missing":          int(df.isnull().sum().sum()),
        "duplicate_rows":         dup_count,
        "outlier_counts":         outlier_counts,
        "unique_counts":          unique_counts,
        "value_counts":           value_counts,
        "category_noise_fracs":   cat_noise_fracs,
        "non_canonical_samples":  non_canonical_map,
        "sample":                 _sanitize_records(df.head(5).to_dict(orient="records")),
    }


def build_observation(data: pd.DataFrame | dict) -> dict:
    """Top-level builder — handles single and multi-table data."""
    if isinstance(data, pd.DataFrame):
        return build_table_observation(data)
    if isinstance(data, dict):
        return {name: build_table_observation(df) for name, df in data.items()}
    return {}