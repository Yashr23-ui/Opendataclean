# env/rewards.py
import pandas as pd

CANONICAL_VALUES = {"Male", "Female", "Electronics", "Clothing", "Food"}


def compute_dirtiness(data):
    if isinstance(data, pd.DataFrame):
        missing = data.isnull().mean().mean()
        duplicates = data.duplicated().mean()

        # Category noise — gives reward signal for normalize_category action
        category_noise = 0.0
        for col in data.select_dtypes(include="object").columns:
            vals = data[col].dropna()
            if len(vals) > 0:
                noise = 1.0 - vals.isin(CANONICAL_VALUES).mean()
                category_noise = max(category_noise, noise * 0.3)

        return missing * 0.4 + duplicates * 0.3 + category_noise * 0.3

    elif isinstance(data, dict):
        total = 0.0
        count = 0
        for _, df in data.items():
            missing = df.isnull().mean().mean()
            duplicates = df.duplicated().mean()

            category_noise = 0.0
            for col in df.select_dtypes(include="object").columns:
                vals = df[col].dropna()
                if len(vals) > 0:
                    noise = 1.0 - vals.isin(CANONICAL_VALUES).mean()
                    category_noise = max(category_noise, noise * 0.3)

            total += missing * 0.4 + duplicates * 0.3 + category_noise * 0.3
            count += 1
        return total / count if count > 0 else 0.0

    return 1.0


def compute_reward(prev_score, new_score, data, original_row_count):
    progress = prev_score - new_score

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