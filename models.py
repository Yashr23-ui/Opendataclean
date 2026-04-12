# models.py
from __future__ import annotations
from typing import Optional, Literal, Dict, Any, List

try:
    from openenv.core.env_server import Action, Observation, State
    OPENENV_AVAILABLE = True
except Exception:   # ImportError or runtime compat errors
    from pydantic import BaseModel
    Action      = BaseModel
    Observation = BaseModel
    State       = BaseModel
    OPENENV_AVAILABLE = False

from pydantic import BaseModel as _BaseModel


# ── Action ────────────────────────────────────────────────────────────────────

class DataCleanAction(Action):
    action_type: Literal[
        "drop_duplicates",
        "drop_missing_rows",
        "fill_missing",
        "cast_type",
        "normalize_category",
        "standardize_date",
        "remove_outliers",
        "select_table",
        "done",
    ]
    column:   Optional[str] = None
    strategy: Optional[str] = None
    value:    Optional[str] = None
    table:    Optional[str] = None


# ── Observation ───────────────────────────────────────────────────────────────

class TableObservation(_BaseModel):
    shape:                  List[int]
    columns:                List[str]
    dtypes:                 Dict[str, str]
    inferred_dtypes:        Optional[Dict[str, str]]          = None
    dtype_mismatches:       Optional[Dict[str, bool]]         = None
    missing_per_column:     Dict[str, int]
    missing_fracs:          Optional[Dict[str, float]]        = None
    total_missing:          int
    duplicate_rows:         int
    outlier_counts:         Optional[Dict[str, int]]          = None
    unique_counts:          Optional[Dict[str, int]]          = None
    value_counts:           Optional[Dict[str, Dict[str, int]]] = None
    category_noise_fracs:   Optional[Dict[str, float]]        = None
    non_canonical_samples:  Optional[Dict[str, List[str]]]    = None
    sample:                 List[Dict[str, Any]]


class DataCleanObservation(Observation):
    # Single-table fields
    shape:                  Optional[List[int]]                    = None
    columns:                Optional[List[str]]                    = None
    dtypes:                 Optional[Dict[str, str]]               = None
    inferred_dtypes:        Optional[Dict[str, str]]               = None
    dtype_mismatches:       Optional[Dict[str, bool]]              = None
    missing_per_column:     Optional[Dict[str, int]]               = None
    missing_fracs:          Optional[Dict[str, float]]             = None
    total_missing:          Optional[int]                          = None
    duplicate_rows:         Optional[int]                          = None
    outlier_counts:         Optional[Dict[str, int]]               = None
    unique_counts:          Optional[Dict[str, int]]               = None
    value_counts:           Optional[Dict[str, Dict[str, int]]]    = None
    category_noise_fracs:   Optional[Dict[str, float]]             = None
    non_canonical_samples:  Optional[Dict[str, List[str]]]         = None
    sample:                 Optional[List[Dict[str, Any]]]         = None

    # Multi-table (hard task)
    tables:    Optional[Dict[str, Any]] = None

    # Injected by server environment wrapper
    reward:    Optional[float]          = None
    done:      Optional[bool]           = None
    metadata:  Optional[Dict[str, Any]] = None


# ── State ─────────────────────────────────────────────────────────────────────

class DataCleanState(State):
    task:         str            = "easy"
    current_step: int            = 0
    max_steps:    int            = 15
    done:         bool           = False
    active_table: Optional[str]  = None
    score:        float          = 0.001


# ── Leaderboard ───────────────────────────────────────────────────────────────

class LeaderboardSubmission(_BaseModel):
    agent_name:  str
    model:       str
    task:        str
    score:       float
    steps:       int
    rewards_sum: float            = 0.0
    seed:        Optional[int]   = None
    episode_id:  Optional[str]   = None
    timestamp:   Optional[str]   = None


class LeaderboardEntry(LeaderboardSubmission):
    timestamp: Optional[str] = None


# ── Session ───────────────────────────────────────────────────────────────────

class SessionCreateRequest(_BaseModel):
    task: str           = "easy"
    seed: Optional[int] = None


class SessionJoinRequest(_BaseModel):
    agent_name: str


class SessionStepRequest(_BaseModel):
    action: DataCleanAction