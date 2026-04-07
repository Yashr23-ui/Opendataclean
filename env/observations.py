# env/observations.py
import pandas as pd
import math


def _sanitize(val):
    """Convert NaN/inf floats to None for JSON compliance."""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val


def _sanitize_records(records):
    """Clean a list of row dicts."""
    return [{k: _sanitize(v) for k, v in row.items()} for row in records]


def build_observation(data):
    if isinstance(data, pd.DataFrame):
        return {
            "shape": list(data.shape),
            "columns": list(data.columns),
            "dtypes": data.dtypes.astype(str).to_dict(),
            "missing_per_column": data.isnull().sum().to_dict(),
            "total_missing": int(data.isnull().sum().sum()),
            "duplicate_rows": int(data.duplicated().sum()),
            "sample": _sanitize_records(data.head(3).to_dict(orient="records")),
        }

    elif isinstance(data, dict):
        obs = {}
        for table_name, df in data.items():
            obs[table_name] = {
                "shape": list(df.shape),
                "columns": list(df.columns),
                "dtypes": df.dtypes.astype(str).to_dict(),
                "missing_per_column": df.isnull().sum().to_dict(),
                "total_missing": int(df.isnull().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "sample": _sanitize_records(df.head(3).to_dict(orient="records")),
            }
        return obs

    return {}