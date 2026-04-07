# env/rewards.py
import pandas as pd


def compute_dirtiness(data):
    if isinstance(data, pd.DataFrame):
        missing = data.isnull().mean().mean()
        duplicates = data.duplicated().mean()
        return missing * 0.5 + duplicates * 0.5

    elif isinstance(data, dict):
        total = 0
        count = 0
        for _, df in data.items():
            missing = df.isnull().mean().mean()
            duplicates = df.duplicated().mean()
            total += missing * 0.5 + duplicates * 0.5
            count += 1
        return total / count if count > 0 else 0

    return 1.0


def compute_reward(prev_score, new_score, data, original_row_count):
    progress = prev_score - new_score

    # Row retention penalty
    retention_penalty = 0.0
    if original_row_count is not None:
        if isinstance(data, pd.DataFrame):
            retention = len(data) / original_row_count if original_row_count > 0 else 1.0
            if retention < 0.8:
                retention_penalty = -(0.8 - retention) * 0.5
        elif isinstance(data, dict) and isinstance(original_row_count, dict):
            for table_name, orig_count in original_row_count.items():
                if table_name in data and orig_count > 0:
                    ret = len(data[table_name]) / orig_count
                    if ret < 0.8:
                        retention_penalty += -(0.8 - ret) * 0.5

    return progress + retention_penalty