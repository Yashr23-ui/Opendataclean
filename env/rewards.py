# env/rewards.py
"""
Per-action step rewards.

Each action is evaluated against the ACTUAL change it caused in the DataFrame.
  +0.10  if the action genuinely improved data quality
  -0.05  if the action was redundant (nothing to fix)
  -0.05  if the column / action was invalid
  -0.05  extra penalty for repeating the same (action, column, strategy) ≥ 2×
  -0.10  additional row-retention penalty if >20% of rows are lost
"""
from __future__ import annotations

import pandas as pd
import numpy as np

# ── Reward constants ──────────────────────────────────────────────────────────
R_CORRECT        = +0.10
R_WRONG          = -0.05
R_EXCESS_ROW_LOSS = -0.10

CANONICAL_VALUES: dict[str, set] = {
    "gender":     {"Male", "Female"},
    "department": {"HR", "Tech", "Sales", "Finance", "Legal"},
    "region":     {"North", "South", "East", "West"},
    "category":   {"Electronics", "Clothing", "Food"},
    "city":       {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"},
}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _outlier_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return 0
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr    = q3 - q1
    return int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum())


def _safe_df(data: pd.DataFrame | dict | None) -> pd.DataFrame | None:
    """Return a single DataFrame if data is one; None if multi-table or None."""
    if isinstance(data, pd.DataFrame):
        return data
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def compute_step_reward(
    action:              dict,
    df_before:           pd.DataFrame | dict,
    df_after:            pd.DataFrame | dict,
    original_row_count:  int | dict,
    action_history:      list[str],
) -> float:
    """
    Return a step reward in roughly [-0.20, +0.10].

    Parameters
    ----------
    action :            The action dict executed this step.
    df_before :         Snapshot of the active table BEFORE the action.
    df_after :          Active table AFTER the action.
    original_row_count: Row count at episode start (int or dict for multi-table).
    action_history :    List of "action_type:column:strategy" keys so far.
    """
    action_type = action.get("action_type", "")
    col         = action.get("column")
    strategy    = action.get("strategy", "")
    action_key  = f"{action_type}:{col}:{strategy}"

    # Repetition penalty (applied in addition to correctness signal)
    repetition_penalty = -0.05 if action_history.count(action_key) >= 2 else 0.0

    # For multi-table hard task — use aggregate dirtiness delta as proxy
    dfb = _safe_df(df_before)
    dfa = _safe_df(df_after)
    if dfb is None or dfa is None:
        base = _delta_reward(df_before, df_after)
        return round(base + repetition_penalty, 4)

    # ── Per-action evaluation ─────────────────────────────────────────────────
    base = _evaluate_action(action_type, col, strategy, dfb, dfa)

    # ── Row-retention sanity check ────────────────────────────────────────────
    orig = (
        original_row_count
        if isinstance(original_row_count, int)
        else original_row_count.get("main", len(dfb))
    )
    retention_penalty = 0.0
    if orig > 0 and len(dfa) / orig < 0.80:
        retention_penalty = R_EXCESS_ROW_LOSS

    return round(base + repetition_penalty + retention_penalty, 4)


def _evaluate_action(
    action_type: str,
    col: str | None,
    strategy: str,
    dfb: pd.DataFrame,
    dfa: pd.DataFrame,
) -> float:
    if action_type == "drop_duplicates":
        removed = dfb.duplicated().sum() - dfa.duplicated().sum()
        return R_CORRECT if removed > 0 else R_WRONG

    if action_type == "drop_missing_rows":
        removed_nulls = dfb.isnull().any(axis=1).sum() - dfa.isnull().any(axis=1).sum()
        return R_CORRECT if removed_nulls > 0 else R_WRONG

    if action_type == "fill_missing":
        if not col or col not in dfb.columns:
            return R_WRONG
        before_null = dfb[col].isnull().sum()
        after_null  = dfa[col].isnull().sum() if col in dfa.columns else before_null
        return R_CORRECT if before_null > after_null else R_WRONG

    if action_type == "cast_type":
        if not col or col not in dfb.columns:
            return R_WRONG
        changed = str(dfb[col].dtype) != str(dfa[col].dtype) if col in dfa.columns else False
        return R_CORRECT if changed else R_WRONG

    if action_type == "normalize_category":
        if not col or col not in dfb.columns:
            return R_WRONG
        canonical = CANONICAL_VALUES.get(col, set())
        if not canonical:
            return R_WRONG
        before_noise = (~dfb[col].dropna().isin(canonical)).sum()
        after_noise  = (~dfa[col].dropna().isin(canonical)).sum() if col in dfa.columns else before_noise
        return R_CORRECT if before_noise > after_noise else R_WRONG

    if action_type == "standardize_date":
        if not col or col not in dfb.columns:
            return R_WRONG
        
        was_datetime = pd.api.types.is_datetime64_any_dtype(dfb[col])
        is_datetime  = pd.api.types.is_datetime64_any_dtype(dfa[col]) if col in dfa.columns else False
        
        if not was_datetime and is_datetime:
            return R_CORRECT
            
        # Fallback metric
        before_valid = pd.to_datetime(dfb[col], format="mixed", dayfirst=False, errors="coerce").notna().sum()
        after_valid  = (
            pd.to_datetime(dfa[col], format="mixed", dayfirst=False, errors="coerce").notna().sum()
            if col in dfa.columns else before_valid
        )
        return R_CORRECT if after_valid > before_valid else R_WRONG

    if action_type == "remove_outliers":
        if not col or col not in dfb.columns:
            return R_WRONG
        before_out = _outlier_count(dfb[col])
        after_out  = _outlier_count(dfa[col]) if col in dfa.columns else before_out
        return R_CORRECT if before_out > after_out else R_WRONG

    # Unknown / unhandled action type
    return R_WRONG


def _delta_reward(before: pd.DataFrame | dict, after: pd.DataFrame | dict) -> float:
    """Dirtiness-delta fallback for the hard multi-table task."""
    def _dirty(d: pd.DataFrame | dict) -> float:
        if isinstance(d, pd.DataFrame):
            return float(d.isnull().mean().mean() + d.duplicated().mean())
        vals = [
            float(df.isnull().mean().mean() + df.duplicated().mean())
            for df in d.values()
        ]
        return sum(vals) / len(vals) if vals else 0.0

    delta = _dirty(before) - _dirty(after)
    return round(min(max(delta, R_WRONG), R_CORRECT), 4)