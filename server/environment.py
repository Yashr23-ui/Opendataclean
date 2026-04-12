from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid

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
    # Multi-table (hard task)
    if any(k in raw_obs for k in ("customers", "sales")):
        tables = {}
        for name, tobs in raw_obs.items():
            if isinstance(tobs, dict) and "shape" in tobs:
                tables[name] = {
                    "shape": list(tobs["shape"]),
                    "columns": tobs.get("columns", []),
                    "dtypes": {k: str(v) for k, v in tobs.get("dtypes", {}).items()},
                    "missing_per_column": {k: int(v) for k, v in tobs.get("missing_per_column", {}).items()},
                    "total_missing": int(tobs.get("total_missing", 0)),
                    "duplicate_rows": int(tobs.get("duplicate_rows", 0)),
                    "sample": tobs.get("sample", []),
                }
        return DataCleanObservation(tables=tables)

    # Single table — guard against missing shape key
    if "shape" not in raw_obs:
        return DataCleanObservation()

    return DataCleanObservation(
        shape=list(raw_obs["shape"]),
        columns=raw_obs.get("columns", []),
        dtypes={k: str(v) for k, v in raw_obs.get("dtypes", {}).items()},
        missing_per_column={k: int(v) for k, v in raw_obs.get("missing_per_column", {}).items()},
        total_missing=int(raw_obs.get("total_missing", 0)),
        duplicate_rows=int(raw_obs.get("duplicate_rows", 0)),
        sample=raw_obs.get("sample", []),
    )


class OpenDataCleanEnvironment(Environment):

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
        obs = _build_typed_obs(raw_obs)
        obs.done = False
        obs.reward = 0.0
        return obs

    def step(self, action: DataCleanAction) -> DataCleanObservation:
        action_dict = action.model_dump(exclude_none=True)
        raw_obs, reward, done, info = self._env.step(action_dict)
        obs = _build_typed_obs(raw_obs)

        # Reward and done go INTO the observation (OpenEnv pattern)
        obs.reward = float(reward)
        obs.done = bool(done)

        if "final_grade" in info:
            self._last_score = info["final_grade"]["score"]
            obs.metadata = {"final_grade": info["final_grade"]}

        return obs  # single object, no tuple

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