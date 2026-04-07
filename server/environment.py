# server/environment.py
from __future__ import annotations
from typing import Any

try:
    from openenv import Environment
    OPENENV_AVAILABLE = True
except ImportError:
    OPENENV_AVAILABLE = False
    class Environment:
        pass

from env.environment import OpenDataCleanEnv
from models import DataCleanAction, DataCleanObservation, DataCleanState, TableObservation


def _build_typed_obs(raw_obs: dict) -> DataCleanObservation:
    """Convert raw dict observation to typed Pydantic model."""
    # Multi-table (hard task)
    if any(k in raw_obs for k in ("customers", "sales")):
        tables = {}
        for name, tobs in raw_obs.items():
            tables[name] = TableObservation(
                shape=list(tobs["shape"]),
                columns=tobs["columns"],
                dtypes={k: str(v) for k, v in tobs["dtypes"].items()},
                missing_per_column={k: int(v) for k, v in tobs["missing_per_column"].items()},
                total_missing=int(tobs["total_missing"]),
                duplicate_rows=int(tobs["duplicate_rows"]),
                sample=tobs["sample"],
            )
        return DataCleanObservation(tables=tables)

    # Single table
    return DataCleanObservation(
        shape=list(raw_obs["shape"]),
        columns=raw_obs["columns"],
        dtypes={k: str(v) for k, v in raw_obs["dtypes"].items()},
        missing_per_column={k: int(v) for k, v in raw_obs["missing_per_column"].items()},
        total_missing=int(raw_obs["total_missing"]),
        duplicate_rows=int(raw_obs["duplicate_rows"]),
        sample=raw_obs["sample"],
    )


class OpenDataCleanEnvironment(Environment):
    """OpenEnv-compliant wrapper around OpenDataCleanEnv."""

    def __init__(self, task: str = "easy"):
        self._env = OpenDataCleanEnv(task=task)
        self._task = task
        self._last_score: float | None = None

    def reset(self) -> DataCleanObservation:
        raw_obs = self._env.reset()
        return _build_typed_obs(raw_obs)

    def step(self, action: DataCleanAction):
        action_dict = action.model_dump(exclude_none=True)
        raw_obs, reward, done, info = self._env.step(action_dict)
        obs = _build_typed_obs(raw_obs)

        if "final_grade" in info:
            self._last_score = info["final_grade"]["score"]

        return obs, float(reward), bool(done)

    def state(self) -> DataCleanState:
        raw = self._env.state()
        return DataCleanState(
            task=raw["task"],
            current_step=raw["current_step"],
            max_steps=raw["max_steps"],
            done=raw["done"],
            active_table=raw.get("active_table"),
            score=self._last_score,
        )