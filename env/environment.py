# env/environment.py
"""
OpenDataCleanEnv — Gymnasium-compatible tabular data cleaning RL environment.

Features
--------
* Subclasses gymnasium.Env (falls back to a thin stub when gymnasium is absent)
* Proper observation_space (Box 101,) and action_space (MultiDiscrete)
* Procedural dataset generation via DatasetGenerator — infinite episode variety
* Per-action step rewards tuned to actual data changes
* Gymnasium API: reset→(obs,info)  step→(obs,reward,terminated,truncated,info)
* Backward-compatible legacy path (dict action in → 4-tuple out) used by server
* render() prints an ANSI table summary
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# ── Optional Gymnasium import ─────────────────────────────────────────────────
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

from env.generator import DatasetGenerator, default_config
from env.observations import build_observation
from env.rewards import compute_step_reward
from env.grader import grade

if GYM_AVAILABLE:
    from env.spaces import (
        OBSERVATION_SPACE, ACTION_SPACE,
        encode_observation, decode_action,
    )
    _BaseEnv = gym.Env
else:
    class _BaseEnv:  # type: ignore[no-redef]
        """Thin stub so the class definition still works without gymnasium."""
        pass


# ── Canonical map used by normalize_category ─────────────────────────────────
_CANONICAL_MAP: dict[str, str] = {
    "m": "Male",        "male": "Male",       "MALE": "Male",        "M": "Male",
    "f": "Female",      "female": "Female",   "FEMALE": "Female",    "F": "Female",
    "hr": "HR",         "H.R": "HR",          "H R": "HR",
    "tech": "Tech",     "TECH": "Tech",       "technology": "Tech",
    "sales": "Sales",   "SALES": "Sales",     "Sls": "Sales",
    "finance": "Finance","FINANCE": "Finance","Fin": "Finance",
    "legal": "Legal",   "LEGAL": "Legal",     "Leg": "Legal",
    "north": "North",   "NORTH": "North",     "N": "North",
    "south": "South",   "SOUTH": "South",     "S": "South",
    "east": "East",     "EAST": "East",       "E": "East",
    "west": "West",     "WEST": "West",       "W": "West",
    "electronics": "Electronics", "ELECTRONICS": "Electronics", "Elec": "Electronics",
    "clothing": "Clothing",      "CLOTHING": "Clothing",       "Cloth": "Clothing",
    "food": "Food",              "FOOD": "Food",               "Fod": "Food",
    "delhi": "Delhi",    "DELHI": "Delhi",    "new delhi": "Delhi",
    "mumbai": "Mumbai",  "MUMBAI": "Mumbai",  "Bombay": "Mumbai",
    "bangalore": "Bangalore", "BANGALORE": "Bangalore", "Bengaluru": "Bangalore",
    "chennai": "Chennai",     "CHENNAI": "Chennai",     "Madras": "Chennai",
    "hyderabad": "Hyderabad", "HYDERABAD": "Hyderabad", "Hyd": "Hyderabad",
}


class OpenDataCleanEnv(_BaseEnv):
    """
    Tabular data cleaning RL environment.

    Parameters
    ----------
    task : str
        "easy" | "medium" | "hard"
    noise_level : float
        0.0 = minimal corruption, 1.0 = maximum.  Default 0.5.
    render_mode : str | None
        Only "ansi" is supported.
    use_generator : bool
        True (default) = procedural generation; False = legacy fixed datasets.
    """

    if GYM_AVAILABLE:
        metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        task:          str   = "easy",
        noise_level:   float = 0.5,
        render_mode:   str | None = None,
        use_generator: bool  = True,
    ) -> None:
        if GYM_AVAILABLE:
            super().__init__()
            self.observation_space = OBSERVATION_SPACE
            self.action_space      = ACTION_SPACE

        self.task_name     = task
        self.noise_level   = noise_level
        self.render_mode   = render_mode
        self.use_generator = use_generator

        # Episode state (populated by reset)
        self.df:                 pd.DataFrame | dict | None = None
        self.metadata:           dict | None                = None
        self.done:               bool                       = False
        self.current_step:       int                        = 0
        self.max_steps:          int                        = 15
        self.original_row_count: int | dict | None          = None
        self.action_history:     list[str]                  = []
        self.active_table:       str                        = "customers"
        self._columns:           list[str]                  = []

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed:    int | None  = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict] | dict:
        """
        Gymnasium API: returns (obs_vector, info).
        Legacy (server) API: returns raw obs dict when gymnasium not installed.
        """
        if GYM_AVAILABLE:
            super().reset(seed=seed)   # seeds np_random

        # ── Generate dataset ──────────────────────────────────────────────────
        if self.use_generator:
            cfg = default_config(self.task_name, seed)
            # Scale corruption rates by noise_level (0.5 = default rates)
            if self.noise_level != 0.5:
                scale              = self.noise_level / 0.5
                cfg.missing_rate   = min(cfg.missing_rate   * scale, 0.40)
                cfg.duplicate_rate = min(cfg.duplicate_rate * scale, 0.30)
                cfg.outlier_rate   = min(cfg.outlier_rate   * scale, 0.20)
                cfg.type_error_rate= min(cfg.type_error_rate* scale, 0.40)
            data, metadata = DatasetGenerator().generate(cfg)
        else:
            # Legacy fixed datasets
            from tasks.task_easy   import load_easy_task
            from tasks.task_medium import load_medium_task
            from tasks.task_hard   import load_hard_task
            loaders = {"easy": load_easy_task, "medium": load_medium_task,
                       "hard": load_hard_task}
            payload  = loaders.get(self.task_name, load_easy_task)()
            data, metadata = payload["data"], payload["metadata"]

        self.df               = data
        self.metadata         = metadata
        self.done             = False
        self.current_step     = 0
        self.action_history   = []
        self.active_table     = "customers"

        if isinstance(self.df, dict):
            self.original_row_count = {k: len(v) for k, v in self.df.items()}
            self._columns           = list(next(iter(self.df.values())).columns)
        else:
            self.original_row_count = len(self.df)
            self._columns           = list(self.df.columns)

        raw_obs = build_observation(self.df)
        info    = {"task": self.task_name, "seed": seed,
                   "metadata": self.metadata}

        if GYM_AVAILABLE:
            vec = encode_observation(
                raw_obs, 0, self.max_steps, isinstance(self.df, dict)
            )
            return vec, info
        return raw_obs   # legacy path for server

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(
        self,
        action: np.ndarray | dict,
    ) -> (tuple[np.ndarray, float, bool, bool, dict]
          | tuple[dict, float, bool, dict]):
        """
        Gymnasium API: (obs, reward, terminated, truncated, info)
        Legacy API (dict action, no gymnasium): (obs, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Episode finished. Call reset().")

        self.current_step += 1

        # ── Decode action ─────────────────────────────────────────────────────
        if GYM_AVAILABLE and isinstance(action, np.ndarray):
            action_dict = decode_action(action, self._columns)
        else:
            action_dict = dict(action)

        action_type = action_dict.get("action_type", "")
        action_key  = (f"{action_type}:"
                       f"{action_dict.get('column', '')}:"
                       f"{action_dict.get('strategy', '')}")

        # Snapshot BEFORE applying action (for per-action reward)
        df_before = self._get_df_copy()

        terminated = False
        truncated  = False
        info: dict = {}

        # ── Route & apply ─────────────────────────────────────────────────────
        if action_type == "select_table":
            table = action_dict.get("table", "customers")
            if isinstance(self.df, dict) and table in self.df:
                self.active_table = table
                self._columns     = list(self.df[table].columns)
            else:
                info["error"] = f"Unknown table: {table}"

        elif action_type == "done":
            terminated = True
            self.done  = True

        else:
            self._apply_action(action_dict)
            if "error" in info:
                pass  # error already set inside _apply_action (not currently)

        # ── Reward ────────────────────────────────────────────────────────────
        if action_type in ("done", "select_table"):
            reward = 0.0
        else:
            df_after = self._get_df_copy()
            reward   = compute_step_reward(
                action_dict,
                df_before,
                df_after,
                self.original_row_count,
                self.action_history,
            )

        self.action_history.append(action_key)

        # ── Truncation ────────────────────────────────────────────────────────
        if self.current_step >= self.max_steps and not terminated:
            truncated = True

        done_flag = terminated or truncated
        if done_flag:
            self.done       = True
            final_grade     = grade(self.df, self.metadata)
            info["final_grade"] = final_grade

        # ── Build observation ─────────────────────────────────────────────────
        raw_obs = build_observation(self.df)

        if GYM_AVAILABLE:
            vec = encode_observation(
                raw_obs, self.current_step, self.max_steps, isinstance(self.df, dict)
            )
            return vec, float(reward), terminated, truncated, info

        # Legacy 4-tuple
        return raw_obs, float(reward), done_flag, info

    # ── Gymnasium extras ──────────────────────────────────────────────────────

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        df = self._get_active_df()
        if df is None:
            return "No active dataframe."
        lines = [
            f"Task: {self.task_name}  "
            f"Step: {self.current_step}/{self.max_steps}  "
            f"Table: {self.active_table}",
            f"Shape: {df.shape}  "
            f"Missing: {int(df.isnull().sum().sum())}  "
            f"Dupes: {int(df.duplicated().sum())}",
            "\n" + str(df.head(3)),
        ]
        out = "\n".join(lines)
        print(out)
        return out

    def close(self) -> None:
        pass

    # ── Informational (used by server) ────────────────────────────────────────

    def state(self) -> dict:
        return {
            "task":         self.task_name,
            "done":         self.done,
            "current_step": self.current_step,
            "max_steps":    self.max_steps,
            "metadata":     self.metadata,
            "active_table": self.active_table,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_active_df(self) -> pd.DataFrame | None:
        if isinstance(self.df, dict):
            return self.df.get(self.active_table)
        return self.df

    def _set_active_df(self, new_df: pd.DataFrame) -> None:
        if isinstance(self.df, dict):
            self.df[self.active_table] = new_df
        else:
            self.df = new_df

    def _get_df_copy(self) -> pd.DataFrame | dict:
        if isinstance(self.df, dict):
            return {k: v.copy() for k, v in self.df.items()}
        return self.df.copy() if self.df is not None else pd.DataFrame()

    def _apply_action(self, action: dict) -> None:
        """Mutate the active DataFrame according to the action dict."""
        df          = self._get_active_df()
        if df is None:
            return

        action_type = action.get("action_type", "")
        col         = action.get("column")
        strategy    = action.get("strategy", "mean")
        target_type = action.get("value")

        if action_type == "drop_duplicates":
            df = df.drop_duplicates()

        elif action_type == "drop_missing_rows":
            if col and col in df.columns:
                df = df.dropna(subset=[col])
            else:
                df = df.dropna()

        elif action_type == "fill_missing":
            if col and col in df.columns:
                if strategy == "mean" and pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].mean())
                elif strategy == "mode":
                    mode_val = df[col].mode()
                    if len(mode_val) > 0:
                        df[col] = df[col].fillna(mode_val[0])

        elif action_type == "cast_type":
            if col and col in df.columns:
                try:
                    if target_type == "int":
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
                    elif target_type == "float":
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
                    elif target_type == "str":
                        df[col] = df[col].astype(str)
                except Exception:
                    pass

        elif action_type == "normalize_category":
            if col and col in df.columns:
                df[col] = df[col].apply(
                    lambda x: _CANONICAL_MAP.get(str(x).strip(), x)
                    if pd.notna(x) else x
                )

        elif action_type == "standardize_date":
            if col and col in df.columns:
                try:
                    # pandas 3.x removed infer_datetime_format; use format='mixed' instead
                    df[col] = pd.to_datetime(
                        df[col], format="mixed", dayfirst=False, errors="coerce"
                    )
                except Exception:
                    try:
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                    except Exception:
                        pass

        elif action_type == "remove_outliers":
            if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                q1  = df[col].quantile(0.25)
                q3  = df[col].quantile(0.75)
                iqr = q3 - q1
                df  = df[
                    (df[col] >= q1 - 1.5 * iqr) &
                    (df[col] <= q3 + 1.5 * iqr)
                ]

        self._set_active_df(df)