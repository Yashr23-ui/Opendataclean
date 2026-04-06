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

        return build_observation(self.df)

    def state(self):
        return {
            "task": self.task_name,
            "done": self.done,
            "current_step": self.current_step,
            "max_steps": self.max_steps,
            "metadata": self.metadata
        }

    def step(self, action):
        if self.done:
            raise Exception("Episode is already finished.")

        self.current_step += 1
        action_type = action.get("action_type")

        # HARD TASK (multi-table) special handling
        if isinstance(self.df, dict):
            obs = build_observation(self.df)

            # allow done even for hard task
            if action_type == "done":
                self.done = True
                final_grade = grade(self.df, self.metadata)
                return obs, 0.0, True, {
                    "final_grade": final_grade,
                    "warning": "Hard task actions not fully implemented yet."
                }

            return obs, -0.05, False, {
                "warning": "Hard task actions not fully implemented yet."
            }

        # ----------------------------
        # SINGLE TABLE ACTIONS
        # ----------------------------

        if action_type == "drop_duplicates":
            self.df = self.df.drop_duplicates()

        elif action_type == "drop_missing_rows":
            self.df = self.df.dropna()

        elif action_type == "fill_missing":
            column = action.get("column")
            strategy = action.get("strategy", "mean")

            if column in self.df.columns:
                if strategy == "mean" and self.df[column].dtype != "object":
                    self.df[column] = self.df[column].fillna(self.df[column].mean())
                elif strategy == "mode":
                    self.df[column] = self.df[column].fillna(self.df[column].mode()[0])

        elif action_type == "cast_type":
            column = action.get("column")
            target_type = action.get("value")

            if column in self.df.columns:
                try:
                    if target_type == "int":
                        self.df[column] = self.df[column].astype("Int64")
                    elif target_type == "float":
                        self.df[column] = self.df[column].astype(float)
                    elif target_type == "str":
                        self.df[column] = self.df[column].astype(str)
                except:
                    pass

        elif action_type == "done":
            self.done = True

        else:
            obs = build_observation(self.df)
            return obs, -0.1, False, {"error": f"Invalid action: {action_type}"}

        # ----------------------------
        # REWARD + FINAL INFO
        # ----------------------------

        new_dirtiness = compute_dirtiness(self.df)
        reward = compute_reward(self.prev_dirtiness, new_dirtiness)
        self.prev_dirtiness = new_dirtiness

        if self.current_step >= self.max_steps:
            self.done = True

        obs = build_observation(self.df)
        info = {}

        if self.done:
            info["final_grade"] = grade(self.df, self.metadata)

        return obs, reward, self.done, info