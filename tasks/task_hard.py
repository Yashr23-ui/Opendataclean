import pandas as pd
from tasks.task_utils import (
    inject_missing_values,
    inject_duplicates,
    inject_category_noise,
    inject_outliers
)


def load_hard_task():
    # customers table
    customers = pd.DataFrame({
        "customer_id": range(1, 501),
        "name": ["User" + str(i) for i in range(1, 501)],
        "city": ["Delhi", "Mumbai", "Delhi", "Bangalore", "Mumbai"] * 100
    })

    # sales table
    sales = pd.DataFrame({
        "order_id": range(1, 501),
        "customer_id": range(1, 501),
        "amount": [100, 200, 300, 400, 500] * 100,
        "category": ["Electronics", "Clothing", "Food", "Electronics", "Food"] * 100
    })

    # inject issues
    customers = inject_missing_values(customers, 0.1)
    customers = inject_duplicates(customers, 0.1)

    sales = inject_missing_values(sales, 0.1)
    sales = inject_duplicates(sales, 0.1)
    sales = inject_outliers(sales, "amount")
    sales = inject_category_noise(sales, "category")

    return {
        "data": {
            "customers": customers,
            "sales": sales
        },
        "metadata": {

            "weights": {
                "no_missing_values": 1.0,
                "no_duplicates": 1.0,
                "no_outliers": 1.5,
                "normalized_categories": 1.5,
                "valid_merge": 2.0,
            },
            "task_id": "hard",
            "description": "Clean, normalize, and merge multiple tables",
            "expected_schema": {
                "customer_id": "int",
                "amount": "float",
                "category": "object"
            },
            "checks": [
                "no_missing_values",
                "no_duplicates",
                "valid_merge",
                "no_outliers",
                "normalized_categories"
            ]
        }
    }