import pandas as pd
from tasks.task_utils import (
    inject_missing_values,
    inject_duplicates,
    inject_type_errors,
    inject_category_noise
)


def load_medium_task():
    data = {
        "customer_id": range(1, 201),
        "age": [22, 35, 45, 29, 50] * 40,
        "income": [20000, 50000, 70000, 30000, 90000] * 40,
        "gender": ["Male", "Female", "Male", "Female", "Male"] * 40,
        "signup_date": pd.date_range("2022-01-01", periods=200)
    }

    df = pd.DataFrame(data)

    # Inject issues
    df = inject_missing_values(df, 0.1)
    df = inject_duplicates(df, 0.1)
    df = inject_type_errors(df, "age")
    df = inject_category_noise(df, "gender")

    # Break date format
    df["signup_date"] = df["signup_date"].astype(str)
    df.loc[df.sample(frac=0.2).index, "signup_date"] = "01/02/2022"

    return {
        "data": df,
        "metadata": {
            "original_row_counts": {"main": len(df)},
            "weights": {
                "no_missing_values": 1.0,
                "no_duplicates": 1.0,
                "correct_types": 1.5,
                "normalized_categories": 1.5,
                "valid_dates": 1.0,
            },
            "task_id": "medium",
            "description": "Fix types, normalize categories, handle missing data",
            "expected_schema": {
                "customer_id": "int",
                "age": "int",
                "income": "int",
                "gender": "object",
                "signup_date": "datetime"
            },
            "checks": [
                "no_missing_values",
                "correct_types",
                "normalized_categories",
                "valid_dates"
            ]
        }
    }