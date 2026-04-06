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
    # Cast to object so pandas allows mixed str/numeric values (pandas 3.x compatible)
    df[column] = df[column].astype(object)
    idx = df.sample(frac=error_fraction).index
    df.loc[idx, column] = df.loc[idx, column].apply(lambda x: str(x) if pd.notna(x) else x)
    return df


def inject_category_noise(df, column):
    df = df.copy()
    mapping = {
        "Male": ["M", "male", "MALE"],
        "Female": ["F", "female", "FEMALE"]
    }
    for correct, variants in mapping.items():
        df.loc[df[column] == correct, column] = random.choice(variants)
    return df


def inject_outliers(df, column, factor=5):
    df = df.copy()
    idx = df.sample(frac=0.05).index
    df.loc[idx, column] = df[column].mean() * factor
    return df