# server/environment.py
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid
from typing import Tuple

try:
    from openenv.core.env_server import Environment
    OPENENV_AVAILABLE = True
except ImportError:
    from pydantic import BaseModel
    class Environment:
        pass
    OPENENV_AVAILABLE = False

from env.environment import OpenDataCleanEnv
from models import DataCleanAction, DataCleanObservation, DataCleanState, TableObservation


def _build_typed_obs(raw_obs: dict) -> DataCleanObservation:
    if any(k in raw_obs for k in ("customers", "sales")):
        tables = {}
        for name, tobs in raw_obs.items():
            tables[name] = {
                "shape": list(tobs["shape"]),
                "columns": tobs["columns"],
                "dtypes": {k: str(v) for k, v in tobs["dtypes"].items()},
                "missing_per_column": {k: int(v) for k, v in tobs["missing_per_column"].items()},
                "total_missing": int(tobs["total_missing"]),
                "duplicate_rows": int(tobs["duplicate_rows"]),
                "sample": tobs["sample"],
            }
        return DataCleanObservation(tables=tables)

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
    """Proper OpenEnv-compliant environment for tabular data cleaning."""

    def __init__(self, task: str = "easy"):
        if OPENENV_AVAILABLE:
            super().__init__()
        self._env = OpenDataCleanEnv(task=task)
        self._task = task
        self._episode_id = str(uuid.uuid4())
        self._last_score: float | None = None

    def reset(self) -> DataCleanObservation:
        self._episode_id = str(uuid.uuid4())
        self._last_score = None
        raw_obs = self._env.reset()
        return _build_typed_obs(raw_obs)

    def step(self, action: DataCleanAction) -> Tuple[DataCleanObservation, float, bool]:
        action_dict = action.model_dump(exclude_none=True)
        raw_obs, reward, done, info = self._env.step(action_dict)
        obs = _build_typed_obs(raw_obs)
        if "final_grade" in info:
            self._last_score = info["final_grade"]["score"]
        return obs, float(reward), bool(done)

    @property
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