from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid

try:
    from openenv.core.env_server import Environment
    OPENENV_AVAILABLE = True
except Exception:   # ImportError or runtime compat errors
    class Environment:  # type: ignore[no-redef]
        pass
    OPENENV_AVAILABLE = False

from env.environment import OpenDataCleanEnv
from env.observations import build_observation
from models import DataCleanAction, DataCleanObservation, DataCleanState, TableObservation


# ── Observation converter ─────────────────────────────────────────────────────

def _dict_to_table_obs(tobs: dict) -> dict:
    """Convert a raw rich-obs dict to a JSON-serialisable dict for the API."""
    return {
        "shape":                 list(tobs.get("shape", [])),
        "columns":               tobs.get("columns", []),
        "dtypes":                {k: str(v) for k, v in tobs.get("dtypes", {}).items()},
        "inferred_dtypes":       {k: str(v) for k, v in tobs.get("inferred_dtypes", {}).items()},
        "dtype_mismatches":      {k: bool(v) for k, v in tobs.get("dtype_mismatches", {}).items()},
        "missing_per_column":    {k: int(v)  for k, v in tobs.get("missing_per_column", {}).items()},
        "missing_fracs":         {k: float(v) for k, v in tobs.get("missing_fracs", {}).items()},
        "total_missing":         int(tobs.get("total_missing", 0)),
        "duplicate_rows":        int(tobs.get("duplicate_rows", 0)),
        "outlier_counts":        {k: int(v)   for k, v in tobs.get("outlier_counts", {}).items()},
        "unique_counts":         {k: int(v)   for k, v in tobs.get("unique_counts",  {}).items()},
        "value_counts":          tobs.get("value_counts",          {}),
        "category_noise_fracs":  {k: float(v) for k, v in tobs.get("category_noise_fracs", {}).items()},
        "non_canonical_samples": tobs.get("non_canonical_samples", {}),
        "sample":                tobs.get("sample", []),
    }


def _build_typed_obs(raw_obs: dict) -> DataCleanObservation:
    """Convert raw build_observation() dict → DataCleanObservation model."""
    # Multi-table (hard task): top-level keys are table names
    if any(k in raw_obs for k in ("customers", "sales")):
        tables = {}
        for name, tobs in raw_obs.items():
            if isinstance(tobs, dict) and "shape" in tobs:
                tables[name] = _dict_to_table_obs(tobs)
        return DataCleanObservation(tables=tables)

    # No useful data yet
    if "shape" not in raw_obs:
        return DataCleanObservation()

    t = _dict_to_table_obs(raw_obs)
    return DataCleanObservation(
        shape                 = t["shape"],
        columns               = t["columns"],
        dtypes                = t["dtypes"],
        inferred_dtypes       = t["inferred_dtypes"],
        dtype_mismatches      = t["dtype_mismatches"],
        missing_per_column    = t["missing_per_column"],
        missing_fracs         = t["missing_fracs"],
        total_missing         = t["total_missing"],
        duplicate_rows        = t["duplicate_rows"],
        outlier_counts        = t["outlier_counts"],
        unique_counts         = t["unique_counts"],
        value_counts          = t["value_counts"],
        category_noise_fracs  = t["category_noise_fracs"],
        non_canonical_samples = t["non_canonical_samples"],
        sample                = t["sample"],
    )


# ── Server environment wrapper ────────────────────────────────────────────────

class OpenDataCleanEnvironment(Environment):
    """
    Wraps OpenDataCleanEnv for the FastAPI server.

    Reads the raw DataFrame directly from env.df after each call so it is
    immune to changes in the gymnasium return-value signature.
    """

    def __init__(self, task: str = "easy") -> None:
        if OPENENV_AVAILABLE:
            super().__init__()
        self._env         = OpenDataCleanEnv(task=task)
        self._task        = task
        self._episode_id  = str(uuid.uuid4())
        self._last_score: float | None = None

    # ── OpenEnv / HTTP API ────────────────────────────────────────────────────

    def reset(self) -> DataCleanObservation:
        self._episode_id = str(uuid.uuid4())
        self._last_score = None

        # Call env.reset() — works with both gymnasium and legacy signatures
        self._env.reset()

        # Build obs from the live DataFrame (independent of return value)
        raw_obs = build_observation(self._env.df)
        obs     = _build_typed_obs(raw_obs)
        obs.done   = False
        obs.reward = 0.0
        return obs

    def step(self, action: DataCleanAction) -> DataCleanObservation:
        action_dict = action.model_dump(exclude_none=True)

        result = self._env.step(action_dict)

        # Unpack 5-tuple (gymnasium) or 4-tuple (legacy)
        if len(result) == 5:
            _, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            _, reward, done, info = result

        # Always read obs from the live DataFrame
        raw_obs = build_observation(self._env.df)
        obs     = _build_typed_obs(raw_obs)
        obs.reward = float(reward)
        obs.done   = bool(done)

        if "final_grade" in info:
            self._last_score = info["final_grade"]["score"]
            obs.metadata     = {"final_grade": info["final_grade"]}

        return obs

    @property
    def state(self) -> DataCleanState:
        raw = self._env.state()
        return DataCleanState(
            task         = raw["task"],
            current_step = raw["current_step"],
            max_steps    = raw["max_steps"],
            done         = raw["done"],
            active_table = raw.get("active_table"),
            score        = self._last_score,
        )