# models.py
from __future__ import annotations
from typing import Optional, Literal, Dict, Any, List
from pydantic import BaseModel


class DataCleanAction(BaseModel):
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
    strategy: Optional[str] = None   # mean | mode
    value: Optional[str] = None      # int | float | str  (for cast_type)
    table: Optional[str] = None      # customers | sales  (for select_table)


class TableObservation(BaseModel):
    shape: List[int]
    columns: List[str]
    dtypes: Dict[str, str]
    missing_per_column: Dict[str, int]
    total_missing: int
    duplicate_rows: int
    sample: List[Dict[str, Any]]


class DataCleanObservation(BaseModel):
    # single-table fields
    shape: Optional[List[int]] = None
    columns: Optional[List[str]] = None
    dtypes: Optional[Dict[str, str]] = None
    missing_per_column: Optional[Dict[str, int]] = None
    total_missing: Optional[int] = None
    duplicate_rows: Optional[int] = None
    sample: Optional[List[Dict[str, Any]]] = None
    # multi-table (hard task)
    tables: Optional[Dict[str, TableObservation]] = None


class DataCleanState(BaseModel):
    task: str
    current_step: int
    max_steps: int
    done: bool
    active_table: Optional[str] = None
    score: Optional[float] = None