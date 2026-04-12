"""env/spaces.py
Fixed-size Gymnasium observation and action spaces.

Observation: flat Box(101,) float32
  [0]   step fraction
  [1]   total missing fraction
  [2]   duplicate fraction
  [3]   outlier fraction
  [4]   dtype-mismatch fraction
  [5 … 5+MAX_COLS*8-1]  per-column features (8 each, padded)
    col[i]+0  missing fraction
    col[i]+1  is_numeric
    col[i]+2  is_datetime
    col[i]+3  is_object
    col[i]+4  outlier fraction
    col[i]+5  unique fraction
    col[i]+6  dtype mismatch flag
    col[i]+7  category noise fraction

Action: MultiDiscrete([9, 13, 3, 4, 3])
  dim 0  action_type   9 types
  dim 1  column_idx    0=N/A, 1-12 = column index
  dim 2  strategy      0=N/A, 1=mean, 2=mode
  dim 3  value         0=N/A, 1=int, 2=float, 3=str
  dim 4  table         0=N/A, 1=customers, 2=sales
"""
from __future__ import annotations

import numpy as np

try:
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

MAX_COLS = 12
OBS_DIM  = 5 + MAX_COLS * 8   # 101

N_ACTIONS = [9, MAX_COLS + 1, 3, 4, 3]   # MultiDiscrete nvec

ACTION_TYPES = [
    "drop_duplicates",    # 0
    "drop_missing_rows",  # 1
    "fill_missing",       # 2
    "cast_type",          # 3
    "normalize_category", # 4
    "standardize_date",   # 5
    "remove_outliers",    # 6
    "select_table",       # 7
    "done",               # 8
]

STRATEGIES = [None, "mean", "mode"]        # index 0, 1, 2
VALUES      = [None, "int", "float", "str"] # index 0, 1, 2, 3
TABLES      = [None, "customers", "sales"]  # index 0, 1, 2

if GYM_AVAILABLE:
    OBSERVATION_SPACE = spaces.Box(
        low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
    )
    ACTION_SPACE = spaces.MultiDiscrete(N_ACTIONS, dtype=np.int64)
else:
    OBSERVATION_SPACE = None
    ACTION_SPACE      = None


# ── Action codec ─────────────────────────────────────────────────────────────

def decode_action(vec: np.ndarray, columns: list[str]) -> dict:
    """Convert a MultiDiscrete action vector → action dict for the env."""
    a_type    = int(vec[0])
    col_idx   = int(vec[1])
    strategy  = int(vec[2])
    value_idx = int(vec[3])
    table_idx = int(vec[4])

    action: dict = {"action_type": ACTION_TYPES[min(a_type, len(ACTION_TYPES) - 1)]}

    if col_idx > 0 and col_idx <= len(columns):
        action["column"] = columns[col_idx - 1]

    s = STRATEGIES[min(strategy, 2)]
    if s:
        action["strategy"] = s

    v = VALUES[min(value_idx, 3)]
    if v:
        action["value"] = v

    t = TABLES[min(table_idx, 2)]
    if t:
        action["table"] = t

    return action


# ── Observation encoder ───────────────────────────────────────────────────────

def encode_observation(
    raw_obs: dict,
    step: int,
    max_steps: int,
    is_hard: bool = False,
) -> np.ndarray:
    """Convert rich observation dict → fixed-size float32 vector."""
    vec = np.zeros(OBS_DIM, dtype=np.float32)

    if max_steps == 0:
        max_steps = 1

    # For hard task: average stats across tables
    if is_hard and any(k in raw_obs for k in ("customers", "sales")):
        tables = [v for v in raw_obs.values()
                  if isinstance(v, dict) and "shape" in v]
        obs = _average_table_obs(tables) if tables else {}
    else:
        obs = raw_obs

    shape  = obs.get("shape", [1, 1])
    n_rows = shape[0] if shape else 1
    n_cols = shape[1] if len(shape) > 1 else 1
    total_cells = max(n_rows * n_cols, 1)

    total_missing  = obs.get("total_missing", 0)
    dup_rows       = obs.get("duplicate_rows", 0)
    outlier_counts = obs.get("outlier_counts", {})
    mismatches     = obs.get("dtype_mismatches", {})
    columns        = obs.get("columns", [])

    # Global features
    vec[0] = step / max_steps
    vec[1] = min(total_missing / total_cells, 1.0)
    vec[2] = min(dup_rows / max(n_rows, 1), 1.0)
    vec[3] = min(sum(outlier_counts.values()) / max(n_rows, 1), 1.0)
    vec[4] = (sum(1 for v in mismatches.values() if v) / max(len(mismatches), 1)
              if mismatches else 0.0)

    # Per-column features
    missing_fracs     = obs.get("missing_fracs", {})
    missing_per       = obs.get("missing_per_column", {})
    dtypes            = obs.get("dtypes", {})
    unique_counts     = obs.get("unique_counts", {})
    cat_noise_fracs   = obs.get("category_noise_fracs", {})

    for i, col in enumerate(columns[:MAX_COLS]):
        base  = 5 + i * 8
        m_frac = float(missing_fracs.get(
            col,
            missing_per.get(col, 0) / max(n_rows, 1)
        ))
        dtype = str(dtypes.get(col, ""))
        out_f = min(outlier_counts.get(col, 0) / max(n_rows, 1), 1.0)
        uniq_f = min(unique_counts.get(col, 0) / max(n_rows, 1), 1.0)

        vec[base + 0] = min(m_frac, 1.0)
        vec[base + 1] = 1.0 if ("int" in dtype or "float" in dtype) else 0.0
        vec[base + 2] = 1.0 if "datetime" in dtype else 0.0
        vec[base + 3] = 1.0 if "object" in dtype else 0.0
        vec[base + 4] = float(out_f)
        vec[base + 5] = float(uniq_f)
        vec[base + 6] = 1.0 if mismatches.get(col, False) else 0.0
        vec[base + 7] = min(float(cat_noise_fracs.get(col, 0.0)), 1.0)

    return vec


def _average_table_obs(tables: list[dict]) -> dict:
    """Average numeric observation fields across multiple tables."""
    if not tables:
        return {}

    agg = dict(tables[0])
    for t in tables[1:]:
        for k in ("total_missing", "duplicate_rows"):
            agg[k] = agg.get(k, 0) + t.get(k, 0)

    n = len(tables)
    for k in ("total_missing", "duplicate_rows"):
        agg[k] = agg[k] / n

    shapes = [t.get("shape", [0, 0]) for t in tables]
    agg["shape"] = [
        int(sum(s[0] for s in shapes) / n),
        max((s[1] if len(s) > 1 else 0) for s in shapes),
    ]
    return agg
