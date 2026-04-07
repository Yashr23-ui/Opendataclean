# env/environment.py
import pandas as pd
from env.observations import build_observation
from env.rewards import compute_dirtiness, compute_reward
from env.grader import grade

from tasks.task_easy import load_easy_task
from tasks.task_medium import load_medium_task
from tasks.task_hard import load_hard_task


class OpenDataCleanEnv:
    def __init__(self, task="easy"):
        self.task_name = task
        self.task_payload = None
        self.df = None
        self.metadata = None
        self.prev_dirtiness = None
        self.done = False
        self.current_step = 0
        self.max_steps = 15
        self.original_row_count = None
        self.action_history = []        # for anti-repetition penalty
        self.active_table = "customers" # for hard task

    def reset(self):
        if self.task_name == "easy":
            self.task_payload = load_easy_task()
        elif self.task_name == "medium":
            self.task_payload = load_medium_task()
        elif self.task_name == "hard":
            self.task_payload = load_hard_task()
        else:
            raise ValueError(f"Unknown task: {self.task_name}")

        self.metadata = self.task_payload["metadata"]
        self.df = self.task_payload["data"]
        self.prev_dirtiness = compute_dirtiness(self.df)
        self.done = False
        self.current_step = 0
        self.action_history = []
        self.active_table = "customers"

        # Track original row count for row retention penalty
        if isinstance(self.df, dict):
            self.original_row_count = {k: len(v) for k, v in self.df.items()}
        else:
            self.original_row_count = len(self.df)

        return build_observation(self.df)

    def state(self):
        return {
            "task": self.task_name,
            "done": self.done,
            "current_step": self.current_step,
            "max_steps": self.max_steps,
            "metadata": self.metadata,
            "active_table": self.active_table,
        }

    def _get_active_df(self):
        """For hard task, return the currently selected table."""
        if isinstance(self.df, dict):
            return self.df.get(self.active_table)
        return self.df

    def _set_active_df(self, new_df):
        """For hard task, update the currently selected table."""
        if isinstance(self.df, dict):
            self.df[self.active_table] = new_df
        else:
            self.df = new_df

    def _check_repetition(self, action):
        """Return penalty if agent is repeating the same useless action."""
        action_key = f"{action.get('action_type')}:{action.get('column', '')}:{action.get('strategy', '')}"
        if self.action_history.count(action_key) >= 2:
            return -0.15
        self.action_history.append(action_key)
        return 0.0

    def step(self, action):
        if self.done:
            raise Exception("Episode is already finished.")

        self.current_step += 1
        action_type = action.get("action_type")

        # Anti-repetition check
        repetition_penalty = self._check_repetition(action)

        # --------------------------------
        # HARD TASK: select_table routing
        # --------------------------------
        if action_type == "select_table":
            table = action.get("table", "customers")
            if isinstance(self.df, dict) and table in self.df:
                self.active_table = table
                obs = build_observation(self.df)
                return obs, 0.0 + repetition_penalty, False, {"selected_table": table}
            else:
                obs = build_observation(self.df)
                return obs, -0.1 + repetition_penalty, False, {"error": f"Unknown table: {table}"}

        # --------------------------------
        # ACTIONS (work on active df)
        # --------------------------------
        df = self._get_active_df()

        if df is None:
            obs = build_observation(self.df)
            return obs, -0.1, False, {"error": "No active dataframe. Use select_table first."}

        if action_type == "drop_duplicates":
            df = df.drop_duplicates()

        elif action_type == "drop_missing_rows":
            col = action.get("column")
            if col and col in df.columns:
                df = df.dropna(subset=[col])
            else:
                df = df.dropna()

        elif action_type == "fill_missing":
            column = action.get("column")
            strategy = action.get("strategy", "mean")
            if column and column in df.columns:
                if strategy == "mean" and pd.api.types.is_numeric_dtype(df[column]):
                    df[column] = df[column].fillna(df[column].mean())
                elif strategy == "mode":
                    mode_val = df[column].mode()
                    if len(mode_val) > 0:
                        df[column] = df[column].fillna(mode_val[0])
            else:
                pass  # invalid column → no change, small penalty below

        elif action_type == "cast_type":
            column = action.get("column")
            target_type = action.get("value")
            if column and column in df.columns:
                try:
                    if target_type == "int":
                        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
                    elif target_type == "float":
                        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
                    elif target_type == "str":
                        df[column] = df[column].astype(str)
                except Exception:
                    pass

        elif action_type == "normalize_category":
            column = action.get("column")
            canonical_map = {
                # gender variants
                "m": "Male", "male": "Male", "MALE": "Male", "M": "Male",
                "f": "Female", "female": "Female", "FEMALE": "Female", "F": "Female",
                # category variants
                "electronics": "Electronics", "ELECTRONICS": "Electronics", "Elec": "Electronics",
                "clothing": "Clothing", "CLOTHING": "Clothing", "Cloth": "Clothing",
                "food": "Food", "FOOD": "Food", "Fod": "Food",
            }
            if column and column in df.columns:
                df[column] = df[column].apply(
                    lambda x: canonical_map.get(str(x).strip(), x) if pd.notna(x) else x
                )

        elif action_type == "standardize_date":
            column = action.get("column")
            if column and column in df.columns:
                try:
                    df[column] = pd.to_datetime(df[column], infer_datetime_format=True, errors="coerce")
                except Exception:
                    pass

        elif action_type == "remove_outliers":
            column = action.get("column")
            if column and column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
                q1 = df[column].quantile(0.25)
                q3 = df[column].quantile(0.75)
                iqr = q3 - q1
                df = df[
                    (df[column] >= q1 - 1.5 * iqr) &
                    (df[column] <= q3 + 1.5 * iqr)
                ]

        elif action_type == "done":
            self._set_active_df(df)
            self.done = True
            obs = build_observation(self.df)
            final_grade = grade(self.df, self.metadata)
            return obs, 0.0, True, {"final_grade": final_grade}

        else:
            obs = build_observation(self.df)
            return obs, -0.1 + repetition_penalty, False, {"error": f"Unknown action: {action_type}"}

        # Write back
        self._set_active_df(df)

        # --------------------------------
        # REWARD
        # --------------------------------
        new_dirtiness = compute_dirtiness(self.df)
        reward = compute_reward(
            self.prev_dirtiness,
            new_dirtiness,
            self.df,
            self.original_row_count
        )
        reward += repetition_penalty
        self.prev_dirtiness = new_dirtiness

        if self.current_step >= self.max_steps:
            self.done = True

        obs = build_observation(self.df)
        info = {}
        if self.done:
            info["final_grade"] = grade(self.df, self.metadata)

        return obs, reward, self.done, info