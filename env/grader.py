# env/grader.py

import pandas as pd
import numpy as np


# -------------------------------
# BASIC CHECK FUNCTIONS
# -------------------------------

def check_no_missing(df):
    return df.isnull().sum().sum() == 0


def check_no_duplicates(df):
    return df.duplicated().sum() == 0


def check_types(df, expected_schema):
    correct = 0
    total = len(expected_schema)

    for col, expected_type in expected_schema.items():
        if col not in df.columns:
            continue

        actual_type = str(df[col].dtype)

        # allow flexibility
        if expected_type == "int" and "int" in actual_type:
            correct += 1
        elif expected_type == "float" and "float" in actual_type:
            correct += 1
        elif expected_type in ["object", "str"] and ("object" in actual_type or "str" in actual_type):
            correct += 1
        elif expected_type == "datetime" and "datetime" in actual_type:
            correct += 1

    return correct / total if total > 0 else 0


def check_normalized_categories(df, column):
    if column not in df.columns:
        return 0

    values = df[column].dropna().unique()

    # crude normalization check
    normalized = [str(v).lower() for v in values]

    return len(set(normalized)) <= len(values)


def check_valid_dates(df, column):
    if column not in df.columns:
        return False

    try:
        pd.to_datetime(df[column])
        return True
    except:
        return False


def check_outliers(df, column):
    if column not in df.columns:
        return False

    if not np.issubdtype(df[column].dtype, np.number):
        return False

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    outliers = df[(df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)]

    return len(outliers) == 0


# -------------------------------
# MAIN GRADER
# -------------------------------

def grade(data, metadata):
    checks = metadata.get("checks", [])
    expected_schema = metadata.get("expected_schema", {})

    results = {}

    # -----------------------
    # SINGLE TABLE
    # -----------------------
    if isinstance(data, pd.DataFrame):

        for check in checks:
            if check == "no_missing_values":
                results[check] = check_no_missing(data)

            elif check == "no_duplicates":
                results[check] = check_no_duplicates(data)

            elif check == "correct_types":
                results[check] = check_types(data, expected_schema)

            elif check == "normalized_categories":
                # assume gender column for medium
                results[check] = check_normalized_categories(data, "gender")

            elif check == "valid_dates":
                results[check] = check_valid_dates(data, "signup_date")

            else:
                results[check] = False

    # -----------------------
    # MULTI TABLE (HARD TASK)
    # -----------------------
    elif isinstance(data, dict):

        customers = data.get("customers")
        sales = data.get("sales")

        for check in checks:

            if check == "no_missing_values":
                results[check] = (
                    check_no_missing(customers) and
                    check_no_missing(sales)
                )

            elif check == "no_duplicates":
                results[check] = (
                    check_no_duplicates(customers) and
                    check_no_duplicates(sales)
                )

            elif check == "no_outliers":
                results[check] = check_outliers(sales, "amount")

            elif check == "normalized_categories":
                results[check] = check_normalized_categories(sales, "category")

            elif check == "valid_merge":
                if "customer_id" in customers.columns and "customer_id" in sales.columns:
                    merged = pd.merge(customers, sales, on="customer_id", how="inner")
                    results[check] = len(merged) > 0
                else:
                    results[check] = False

            else:
                results[check] = False

    else:
        return {"score": 0.0, "details": {"error": "Invalid data format"}}

    # -----------------------
    # SCORE CALCULATION
    # -----------------------

    total_checks = len(results)
    passed = 0

    for v in results.values():
        if isinstance(v, bool) and v:
            passed += 1
        elif isinstance(v, float):
            passed += v

    score = passed / total_checks if total_checks > 0 else 0

    return {
        "score": round(score, 3),
        "details": results
    }