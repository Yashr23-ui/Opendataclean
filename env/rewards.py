# env/rewards.py

import pandas as pd

def compute_dirtiness(data):
    # single table
    if isinstance(data, pd.DataFrame):
        missing = data.isnull().mean().mean()
        duplicates = data.duplicated().mean()
        return missing + duplicates

    # multiple tables
    elif isinstance(data, dict):
        total = 0
        count = 0
        for _, df in data.items():
            missing = df.isnull().mean().mean()
            duplicates = df.duplicated().mean()
            total += (missing + duplicates)
            count += 1
        return total / count if count > 0 else 0

    return 1.0


def compute_reward(prev_score, new_score):
    return prev_score - new_score