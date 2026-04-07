# models.py
from __future__ import annotations
from typing import Optional, Literal, Dict, Any, List

try:
    from openenv.core.env_server import Action, Observation, State
    OPENENV_AVAILABLE = True
except ImportError:
    from pydantic import BaseModel
    Action = BaseModel
    Observation = BaseModel
    State = BaseModel
    OPENENV_AVAILABLE = False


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
    column: Optional[str] = None
    strategy: Optional[str] = None
    value: Optional[str] = None
    table: Optional[str] = None


class TableObservation(Action):  # reuse BaseModel behavior
    shape: List[int]
    columns: List[str]
    dtypes: Dict[str, str]
    missing_per_column: Dict[str, int]
    total_missing: int
    duplicate_rows: int
    sample: List[Dict[str, Any]]


class DataCleanObservation(Observation):
    shape: Optional[List[int]] = None
    columns: Optional[List[str]] = None
    dtypes: Optional[Dict[str, str]] = None
    missing_per_column: Optional[Dict[str, int]] = None
    total_missing: Optional[int] = None
    duplicate_rows: Optional[int] = None
    sample: Optional[List[Dict[str, Any]]] = None
    tables: Optional[Dict[str, Any]] = None


class DataCleanState(State):
    task: str = "easy"
    current_step: int = 0
    max_steps: int = 15
    done: bool = False
    active_table: Optional[str] = None
    score: Optional[float] = None