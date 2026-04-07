import pandas as pd
from tasks.task_utils import inject_missing_values, inject_duplicates


def load_easy_task():
    # clean base dataset
    data = {
        "employee_id": range(1, 101),
        "age": [25, 30, 35, 28, 40] * 20,
        "salary": [30000, 40000, 50000, 35000, 60000] * 20,
        "department": ["HR", "Tech", "Sales", "HR", "Tech"] * 20,
    }

    df = pd.DataFrame(data)

    # introduce dirtiness
    df = inject_missing_values(df, 0.1)
    df = inject_duplicates(df, 0.1)

    return {
        "data": df,
        "metadata": {
            "original_row_counts": {"main": len(df)},
            "weights": {
                "no_missing_values": 1.0,
                "no_duplicates": 1.0,
                "row_retention": 0.5,
            },
            "checks": [
                "no_missing_values",
                "no_duplicates",
                "row_retention",
            ],
            "task_id": "easy",
            "description": "Clean missing values and remove duplicates",
            "expected_schema": {
                "employee_id": "int",
                "age": "int",
                "salary": "int",
                "department": "object"
            },
            "checks": [
                "no_missing_values",
                "no_duplicates"
            ]
        }
    }