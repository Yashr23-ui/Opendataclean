# tasks/task_utils.py
import pandas as pd
import numpy as np
import random

def inject_missing_values(df, fraction=0.1):
    df = df.copy()
    for col in df.columns:
        df.loc[df.sample(frac=fraction).index, col] = np.nan
    return df


def inject_duplicates(df, fraction=0.1):
    duplicates = df.sample(frac=fraction)
    return pd.concat([df, duplicates], ignore_index=True)


def inject_type_errors(df, column, error_fraction=0.2):
    df = df.copy()
    # Cast to object FIRST so pandas accepts mixed str/numeric
    df[column] = df[column].astype(object)
    # Only inject on non-NaN rows to avoid the StringArray + NaN crash
    non_null_idx = df[df[column].notna()].sample(frac=error_fraction).index
    df.loc[non_null_idx, column] = df.loc[non_null_idx, column].apply(lambda x: str(x))
    return df


def inject_category_noise(df, column):
    df = df.copy()
    mapping = {
        "Male":   ["M", "male", "MALE", "m"],
        "Female": ["F", "female", "FEMALE", "f"],
        "Electronics": ["electronics", "ELECTRONICS", "Elec"],
        "Clothing":    ["clothing", "CLOTHING", "Cloth"],
        "Food":        ["food", "FOOD", "Fod"],
    }
    # Apply a RANDOM variant per row (not the same variant for all rows)
    def noisy(val):
        if val in mapping:
            return random.choice(mapping[val])
        return val
    df[column] = df[column].apply(noisy)
    return df


def inject_outliers(df, column, factor=5):
    df = df.copy()
    idx = df.sample(frac=0.05).index
    df.loc[idx, column] = df[column].mean() * factor
    return df