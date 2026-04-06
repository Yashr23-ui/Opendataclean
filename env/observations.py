# env/observations.py

import pandas as pd


def build_observation(data):
    """
    Build a human-readable observation dict from the current DataFrame state.
    Supports both a single DataFrame and a dict of DataFrames (hard task).
    """
    if isinstance(data, pd.DataFrame):
        return {
            "shape": data.shape,
            "columns": list(data.columns),
            "dtypes": data.dtypes.astype(str).to_dict(),
            "missing_per_column": data.isnull().sum().to_dict(),
            "total_missing": int(data.isnull().sum().sum()),
            "duplicate_rows": int(data.duplicated().sum()),
            "sample": data.head(3).to_dict(orient="records"),
        }

    elif isinstance(data, dict):
        obs = {}
        for table_name, df in data.items():
            obs[table_name] = {
                "shape": df.shape,
                "columns": list(df.columns),
                "dtypes": df.dtypes.astype(str).to_dict(),
                "missing_per_column": df.isnull().sum().to_dict(),
                "total_missing": int(df.isnull().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "sample": df.head(3).to_dict(orient="records"),
            }
        return obs

    return {}