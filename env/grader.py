# env/grader.py
import pandas as pd
import numpy as np


def _clamp(value):
    """Ensure score is strictly between 0 and 1 (exclusive)."""
    return max(0.001, min(0.999, float(value)))


def check_no_missing(df):
    total = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return _clamp(1.0)
    return _clamp(round(1.0 - (total / total_cells), 3))


def check_no_duplicates(df):
    return _clamp(1.0 if df.duplicated().sum() == 0 else 0.0)


def check_types(df, expected_schema):
    correct = 0
    total = len(expected_schema)
    for col, expected_type in expected_schema.items():
        if col not in df.columns:
            continue
        actual_type = str(df[col].dtype)
        if expected_type == "int" and "int" in actual_type.lower():
            correct += 1
        elif expected_type == "float" and "float" in actual_type.lower():
            correct += 1
        elif expected_type in ["object", "str"] and ("object" in actual_type or "str" in actual_type):
            correct += 1
        elif expected_type == "datetime" and "datetime" in actual_type.lower():
            correct += 1
    return _clamp(correct / total if total > 0 else 0.0)


def check_normalized_categories(df, column, canonical_values):
    """Returns fraction of non-null values that match canonical form exactly."""
    if column not in df.columns:
        return _clamp(0.0)
    valid = df[column].dropna()
    if len(valid) == 0:
        return _clamp(0.0)
    matches = valid.isin(canonical_values).mean()
    return _clamp(round(float(matches), 3))


def check_valid_dates(df, column):
    if column not in df.columns:
        return _clamp(0.0)
    try:
        parsed = pd.to_datetime(df[column], errors="coerce")
        valid_frac = parsed.notna().mean()
        return _clamp(round(float(valid_frac), 3))
    except Exception:
        return _clamp(0.0)


def check_outliers(df, column):
    if column not in df.columns:
        return _clamp(0.0)
    if not np.issubdtype(df[column].dtype, np.number):
        return _clamp(0.0)
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    outlier_mask = (df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)
    outlier_frac = outlier_mask.mean()
    return _clamp(round(1.0 - float(outlier_frac), 3))


def check_row_retention(df, original_count):
    if original_count == 0:
        return _clamp(1.0)
    retention = len(df) / original_count
    return _clamp(round(min(retention, 1.0), 3))


# Canonical category sets per column -- used to grade normalization
_CANONICAL_SETS = {
    "gender":     {"Male", "Female"},
    "department": {"HR", "Tech", "Sales", "Finance", "Legal"},
    "region":     {"North", "South", "East", "West"},
    "category":   {"Electronics", "Clothing", "Food"},
    "city":       {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"},
}


def _check_all_normalized_categories(df):
    """
    Check normalization across all known categorical columns present in df.
    Returns average score across all matched columns.
    """
    scores = []
    for col, canonical in _CANONICAL_SETS.items():
        if col in df.columns:
            scores.append(check_normalized_categories(df, col, canonical))
    if not scores:
        return _clamp(1.0)  # No categorical columns to check
    return _clamp(round(sum(scores) / len(scores), 3))


def grade(data, metadata):
    checks = metadata.get("checks", [])
    expected_schema = metadata.get("expected_schema", {})
    original_counts = metadata.get("original_row_counts", {})
    weights = metadata.get("weights", {})

    results = {}

    # -----------------------
    # SINGLE TABLE
    # -----------------------
    if isinstance(data, pd.DataFrame):
        orig_count = original_counts.get("main", len(data))

        for check in checks:
            if check == "no_missing_values":
                results[check] = check_no_missing(data)
            elif check == "no_duplicates":
                results[check] = check_no_duplicates(data)
            elif check == "correct_types":
                results[check] = check_types(data, expected_schema)
            elif check == "normalized_categories":
                # FIX: check all known categorical columns present, not just "gender"
                results[check] = _check_all_normalized_categories(data)
            elif check == "valid_dates":
                results[check] = check_valid_dates(data, "signup_date")
            elif check == "row_retention":
                results[check] = check_row_retention(data, orig_count)
            else:
                results[check] = _clamp(0.0)

    # -----------------------
    # MULTI TABLE (HARD)
    # -----------------------
    elif isinstance(data, dict):
        customers = data.get("customers", pd.DataFrame())
        sales = data.get("sales", pd.DataFrame())

        for check in checks:
            if check == "no_missing_values":
                c = check_no_missing(customers)
                s = check_no_missing(sales)
                results[check] = _clamp(round((c + s) / 2, 3))
            elif check == "no_duplicates":
                c = check_no_duplicates(customers)
                s = check_no_duplicates(sales)
                results[check] = _clamp(round((c + s) / 2, 3))
            elif check == "no_outliers":
                results[check] = check_outliers(sales, "amount")
            elif check == "normalized_categories":
                results[check] = check_normalized_categories(
                    sales, "category", {"Electronics", "Clothing", "Food"}
                )
            elif check == "correct_types":
                # Check types across both tables
                c_score = check_types(customers, expected_schema)
                s_score = check_types(sales, expected_schema)
                results[check] = _clamp(round((c_score + s_score) / 2, 3))
            elif check == "valid_merge":
                if "customer_id" in customers.columns and "customer_id" in sales.columns:
                    try:
                        c_tmp = customers.copy()
                        s_tmp = sales.copy()
                        c_tmp["customer_id"] = pd.to_numeric(c_tmp["customer_id"], errors="coerce")
                        s_tmp["customer_id"] = pd.to_numeric(s_tmp["customer_id"], errors="coerce")
                        merged        = pd.merge(c_tmp, s_tmp, on="customer_id", how="inner")
                        expected_rows = len(customers) * 0.8
                        results[check] = _clamp(
                            1.0 if len(merged) >= expected_rows
                            else round(len(merged) / max(len(customers), 1), 3)
                        )
                    except Exception:
                        results[check] = _clamp(0.0)
                else:
                    results[check] = _clamp(0.0)
            else:
                results[check] = _clamp(0.0)

    else:
        return {"score": 0.001, "details": {"error": "Invalid data format"}}

    # -----------------------
    # WEIGHTED SCORE
    # -----------------------
    total_weight = 0.0
    weighted_sum = 0.0

    for check, result in results.items():
        w = weights.get(check, 1.0)
        val = float(result) if isinstance(result, (int, float, bool)) else 0.0
        weighted_sum += w * val
        total_weight += w

    final_score = weighted_sum / total_weight if total_weight > 0 else 0.0
    final_score = _clamp(final_score)

    return {
        "score": round(final_score, 3),
        "details": results
    }