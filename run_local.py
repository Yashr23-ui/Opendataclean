import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.environment import OpenDataCleanEnv
from env.grader import grade

for task in ["easy", "medium", "hard"]:
    print(f"\n{'='*50}")
    print(f"  TASK: {task.upper()}")
    print(f"{'='*50}")

    env = OpenDataCleanEnv(task=task)

    # reset() returns (obs_vec, info) when gymnasium is installed
    result = env.reset(seed=42)
    if isinstance(result, tuple):
        obs_vec, info = result
        print(f"Obs vector shape : {obs_vec.shape}")
        print(f"Seed             : {info.get('seed')}")
    else:
        print("Obs (legacy dict):", result)

    # Show dataset stats from the live DataFrame
    import pandas as pd
    df = env.df if not isinstance(env.df, dict) else next(iter(env.df.values()))
    print(f"Dataset shape    : {df.shape}")
    print(f"Missing values   : {int(df.isnull().sum().sum())}")
    print(f"Duplicate rows   : {int(df.duplicated().sum())}")
    print(f"Columns          : {list(df.columns)}")

    # Sample action sequence per task
    if task == "easy":
        actions = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "age",    "strategy": "mean"},
            {"action_type": "fill_missing", "column": "salary", "strategy": "mean"},
            {"action_type": "done"},
        ]
    elif task == "medium":
        actions = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing",       "column": "age",         "strategy": "mean"},
            {"action_type": "fill_missing",       "column": "income",      "strategy": "mean"},
            {"action_type": "normalize_category", "column": "gender"},
            {"action_type": "standardize_date",   "column": "signup_date"},
            {"action_type": "done"},
        ]
    else:  # hard
        actions = [
            {"action_type": "select_table",      "table": "customers"},
            {"action_type": "drop_duplicates"},
            {"action_type": "select_table",      "table": "sales"},
            {"action_type": "normalize_category","column": "category"},
            {"action_type": "done"},
        ]

    for i, action in enumerate(actions, start=1):
        print(f"\n  Step {i}: {action}")
        step_result = env.step(action)

        # Handle 5-tuple (gymnasium) or 4-tuple (legacy)
        if len(step_result) == 5:
            _, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        else:
            _, reward, done, info = step_result

        print(f"    reward={reward:+.3f}  done={done}  error={info.get('error', 'none')}")
        if done:
            break

    # Final grade
    final = grade(env.df, env.metadata)
    print(f"\n  FINAL SCORE : {final['score']:.3f}")
    print(f"  DETAILS     : {final['details']}")