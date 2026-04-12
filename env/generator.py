"""env/generator.py
Procedural dirty-dataset factory.
Generates a fresh, randomised dirty DataFrame (or dict of DataFrames for the hard task)
on every call to DatasetGenerator().generate().  All randomness is seeded, so the same
seed always produces the same episode — crucial for multi-agent tournament mode.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


# ── Realistic column name / value pools ─────────────────────────────────────

_NUMERIC_POOLS: dict[str, list[tuple]] = {
    "easy":   [("employee_id", 1, 9999), ("age", 18, 70), ("salary", 25_000, 120_000)],
    "medium": [("customer_id", 1, 9999), ("age", 18, 70), ("income", 15_000, 150_000)],
    "hard":   [("customer_id", 1, 9999), ("amount", 50, 2000), ("order_id", 1, 9999)],
}

_CATEGORICAL_POOLS: dict[str, list[tuple]] = {
    "easy":   [("department", ["HR", "Tech", "Sales", "Finance", "Legal"])],
    "medium": [("gender", ["Male", "Female"]),
               ("region",  ["North", "South", "East", "West"])],
    "hard":   [("category", ["Electronics", "Clothing", "Food"]),
               ("city",     ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"])],
}

# Canonical category sets (used by observations, rewards, grader)
CANONICAL_CATEGORIES: dict[str, set] = {
    "gender":     {"Male", "Female"},
    "department": {"HR", "Tech", "Sales", "Finance", "Legal"},
    "region":     {"North", "South", "East", "West"},
    "category":   {"Electronics", "Clothing", "Food"},
    "city":       {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"},
}

# Noisy variant map for every canonical value
CATEGORY_NOISE_MAP: dict[str, list[str]] = {
    "Male":        ["M", "male", "MALE", "m"],
    "Female":      ["F", "female", "FEMALE", "f"],
    "HR":          ["hr", "H.R", "H R"],
    "Tech":        ["tech", "TECH", "technology"],
    "Sales":       ["sales", "SALES", "Sls"],
    "Finance":     ["finance", "FINANCE", "Fin"],
    "Legal":       ["legal", "LEGAL", "Leg"],
    "North":       ["north", "NORTH", "N"],
    "South":       ["south", "SOUTH", "S"],
    "East":        ["east", "EAST", "E"],
    "West":        ["west", "WEST", "W"],
    "Electronics": ["electronics", "ELECTRONICS", "Elec"],
    "Clothing":    ["clothing", "CLOTHING", "Cloth"],
    "Food":        ["food", "FOOD", "Fod"],
    "Delhi":       ["delhi", "DELHI", "new delhi"],
    "Mumbai":      ["mumbai", "MUMBAI", "Bombay"],
    "Bangalore":   ["bangalore", "BANGALORE", "Bengaluru"],
    "Chennai":     ["chennai", "CHENNAI", "Madras"],
    "Hyderabad":   ["hyderabad", "HYDERABAD", "Hyd"],
}


# ── Config dataclass ─────────────────────────────────────────────────────────

@dataclass
class GeneratorConfig:
    task: str             = "easy"
    seed: int | None      = None
    n_rows: int           = 100
    missing_rate: float         = 0.10
    duplicate_rate: float       = 0.10
    outlier_rate: float         = 0.05
    type_error_rate: float      = 0.15
    category_noise_rate: float  = 0.50
    date_format_mix: bool       = False


def default_config(task: str, seed: int | None = None) -> GeneratorConfig:
    """Return sensible defaults per task difficulty."""
    base: dict[str, Any] = {"task": task, "seed": seed}
    if task == "easy":
        return GeneratorConfig(**base, n_rows=100,
                               missing_rate=0.10, duplicate_rate=0.10,
                               type_error_rate=0.0, category_noise_rate=0.0,
                               date_format_mix=False)
    elif task == "medium":
        return GeneratorConfig(**base, n_rows=200,
                               missing_rate=0.10, duplicate_rate=0.10,
                               type_error_rate=0.20, category_noise_rate=0.50,
                               date_format_mix=True)
    else:  # hard
        return GeneratorConfig(**base, n_rows=500,
                               missing_rate=0.10, duplicate_rate=0.10,
                               outlier_rate=0.05, type_error_rate=0.10,
                               category_noise_rate=0.50, date_format_mix=False)


# ── Generator ────────────────────────────────────────────────────────────────

class DatasetGenerator:
    """
    Generates a fresh dirty dataset per episode.

    Usage
    -----
    >>> gen = DatasetGenerator()
    >>> df, meta = gen.generate(task="easy", seed=42)
    >>> df2, meta2 = gen.generate(task="hard", seed=7)
    """

    def generate(
        self,
        config: GeneratorConfig | None = None,
        task: str = "easy",
        seed: int | None = None,
    ) -> tuple[pd.DataFrame | dict[str, pd.DataFrame], dict[str, Any]]:
        if config is None:
            config = default_config(task, seed)

        rng_np = np.random.default_rng(config.seed)
        rng_py = random.Random(config.seed)

        if config.task == "hard":
            return self._generate_hard(config, rng_np, rng_py)
        else:
            return self._generate_single(config, rng_np, rng_py)

    # ── Single-table (easy / medium) ─────────────────────────────────────────

    def _generate_single(
        self,
        cfg: GeneratorConfig,
        rng_np: np.random.Generator,
        rng_py: random.Random,
    ) -> tuple[pd.DataFrame, dict]:
        n              = cfg.n_rows
        numeric_cols   = _NUMERIC_POOLS.get(cfg.task, _NUMERIC_POOLS["easy"])
        cat_cols       = _CATEGORICAL_POOLS.get(cfg.task, _CATEGORICAL_POOLS["easy"])

        data: dict[str, Any] = {}

        # Numeric columns — realistic integer ranges
        for col_name, lo, hi in numeric_cols:
            data[col_name] = rng_np.integers(lo, hi, size=n).tolist()

        # Categorical columns — uniform random choice from value set
        for col_name, values in cat_cols:
            data[col_name] = [rng_py.choice(values) for _ in range(n)]

        # Date column if applicable
        if cfg.date_format_mix or cfg.task == "medium":
            dates = pd.date_range("2020-01-01", periods=n, freq="D")
            data["signup_date"] = dates.strftime("%Y-%m-%d").tolist()

        df = pd.DataFrame(data)
        original_row_count = len(df)

        # Inject corruption
        df, corruption_map = self._inject_all(df, cfg, rng_np, rng_py)

        checks, weights = self._build_checks(corruption_map)
        metadata = {
            "task_id":              cfg.task,
            "description":         f"Auto-generated {cfg.task} cleaning task",
            "seed":                 cfg.seed,
            "original_row_counts": {"main": original_row_count},
            "corruption_map":       corruption_map,
            "checks":               checks,
            "weights":              weights,
            "expected_schema":     self._build_schema(df, cfg),
        }
        return df, metadata

    # ── Multi-table (hard) ───────────────────────────────────────────────────

    def _generate_hard(
        self,
        cfg: GeneratorConfig,
        rng_np: np.random.Generator,
        rng_py: random.Random,
    ) -> tuple[dict[str, pd.DataFrame], dict]:
        n = cfg.n_rows

        customers = pd.DataFrame({
            "customer_id": list(range(1, n + 1)),
            "name":        [f"User{i}" for i in range(1, n + 1)],
            "city":        [rng_py.choice(["Delhi", "Mumbai", "Bangalore",
                                           "Chennai", "Hyderabad"]) for _ in range(n)],
        })
        sales = pd.DataFrame({
            "order_id":    list(range(1, n + 1)),
            "customer_id": list(range(1, n + 1)),
            "amount":      rng_np.integers(50, 2000, size=n).tolist(),
            "category":    [rng_py.choice(["Electronics", "Clothing", "Food"])
                            for _ in range(n)],
        })

        orig_counts = {"customers": len(customers), "sales": len(sales)}

        customers, cm_c = self._inject_all(
            customers, cfg, rng_np, rng_py,
            skip={"type_errors", "category_noise", "outliers"},
        )
        sales, cm_s = self._inject_all(sales, cfg, rng_np, rng_py)

        checks  = ["no_missing_values", "no_duplicates", "no_outliers",
                   "normalized_categories", "valid_merge"]
        weights = {"no_missing_values": 1.0, "no_duplicates": 1.0,
                   "no_outliers": 1.5, "normalized_categories": 1.5, "valid_merge": 2.0}

        metadata = {
            "task_id":              "hard",
            "description":         "Auto-generated hard multi-table cleaning task",
            "seed":                 cfg.seed,
            "original_row_counts": orig_counts,
            "corruption_map":      {"customers": cm_c, "sales": cm_s},
            "checks":              checks,
            "weights":             weights,
            "expected_schema":     {"customer_id": "int", "amount": "float",
                                    "category": "object"},
        }
        return {"customers": customers, "sales": sales}, metadata

    # ── Injection pipeline ───────────────────────────────────────────────────

    def _inject_all(
        self,
        df: pd.DataFrame,
        cfg: GeneratorConfig,
        rng_np: np.random.Generator,
        rng_py: random.Random,
        skip: set[str] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        skip = skip or set()
        cm: dict[str, Any] = {}

        if "missing" not in skip and cfg.missing_rate > 0:
            df = self._inject_missing(df, cfg.missing_rate, rng_np)
            cm["missing"] = cfg.missing_rate

        if "outliers" not in skip and cfg.outlier_rate > 0:
            df, out_cols = self._inject_outliers(df, cfg.outlier_rate, rng_np)
            if out_cols:
                cm["outliers"] = out_cols

        if "type_errors" not in skip and cfg.type_error_rate > 0:
            df, err_cols = self._inject_type_errors(df, cfg.type_error_rate, rng_np)
            if err_cols:
                cm["type_errors"] = err_cols

        if "category_noise" not in skip and cfg.category_noise_rate > 0:
            df, noise_cols = self._inject_category_noise(df, cfg.category_noise_rate, rng_py)
            if noise_cols:
                cm["category_noise"] = noise_cols

        if cfg.date_format_mix and "signup_date" in df.columns:
            df = self._inject_date_format_mix(df, "signup_date", rng_py)
            cm["date_format_mix"] = ["signup_date"]

        # Inject duplicates LAST so they exactly copy the noisy rows and remain detectable
        if "duplicates" not in skip and cfg.duplicate_rate > 0:
            before = len(df)
            df = self._inject_duplicates(df, cfg.duplicate_rate, rng_np)
            cm["duplicates"] = len(df) - before

        return df, cm

    # ── Corruption helpers ───────────────────────────────────────────────────

    @staticmethod
    def _inject_missing(
        df: pd.DataFrame, rate: float, rng: np.random.Generator
    ) -> pd.DataFrame:
        df = df.copy()
        n  = len(df)
        for col in df.columns:
            n_missing = max(1, int(n * rate))
            idx = rng.choice(n, size=min(n_missing, n), replace=False)
            df.iloc[idx, df.columns.get_loc(col)] = np.nan
        return df

    @staticmethod
    def _inject_duplicates(
        df: pd.DataFrame, rate: float, rng: np.random.Generator
    ) -> pd.DataFrame:
        n_dups = max(1, int(len(df) * rate))
        idx    = rng.choice(len(df), size=n_dups, replace=True)
        dups   = df.iloc[idx]
        return pd.concat([df, dups], ignore_index=True)

    @staticmethod
    def _inject_outliers(
        df: pd.DataFrame, rate: float, rng: np.random.Generator
    ) -> tuple[pd.DataFrame, list[str]]:
        df       = df.copy()
        out_cols: list[str] = []
        for col in df.select_dtypes(include="number").columns:
            n_out = max(1, int(len(df) * rate))
            idx   = rng.choice(len(df), size=min(n_out, len(df)), replace=False)
            mean  = float(df[col].mean())
            factor = int(rng.integers(5, 11))
            df.iloc[idx, df.columns.get_loc(col)] = mean * factor
            out_cols.append(col)
        return df, out_cols

    @staticmethod
    def _inject_type_errors(
        df: pd.DataFrame, rate: float, rng: np.random.Generator
    ) -> tuple[pd.DataFrame, list[str]]:
        df       = df.copy()
        err_cols: list[str] = []
        for col in df.select_dtypes(include="number").columns:
            non_null = df[df[col].notna()].index
            n_err    = max(1, int(len(non_null) * rate))
            if len(non_null) < n_err:
                continue
            idx = rng.choice(non_null, size=n_err, replace=False)
            df[col] = df[col].astype(object)
            for i in idx:
                val = df.at[i, col]
                try:
                    df.at[i, col] = str(int(val)) + "x"
                except Exception:
                    pass
            err_cols.append(col)
        return df, err_cols

    @staticmethod
    def _inject_category_noise(
        df: pd.DataFrame, rate: float, rng: random.Random
    ) -> tuple[pd.DataFrame, list[str]]:
        df         = df.copy()
        noise_cols: list[str] = []
        for col in df.select_dtypes(include="object").columns:
            if col not in CANONICAL_CATEGORIES:
                continue
            def corrupt(val: Any, _col: str = col) -> Any:
                if pd.isna(val):
                    return val
                alts = CATEGORY_NOISE_MAP.get(str(val))
                if alts and rng.random() < rate:
                    return rng.choice(alts)
                return val
            df[col] = df[col].apply(corrupt)
            noise_cols.append(col)
        return df, noise_cols

    @staticmethod
    def _inject_date_format_mix(
        df: pd.DataFrame, col: str, rng: random.Random
    ) -> pd.DataFrame:
        formats = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d %b %Y"]
        df      = df.copy()
        def reformat(val: Any) -> Any:
            if pd.isna(val):
                return val
            try:
                return pd.to_datetime(val).strftime(rng.choice(formats))
            except Exception:
                return val
        df[col] = df[col].apply(reformat)
        return df

    # ── Metadata helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _build_checks(corruption_map: dict) -> tuple[list[str], dict[str, float]]:
        checks:  list[str]        = []
        weights: dict[str, float] = {}
        if "missing"         in corruption_map:
            checks.append("no_missing_values");    weights["no_missing_values"]    = 1.0
        if "duplicates"      in corruption_map:
            checks.append("no_duplicates");        weights["no_duplicates"]        = 1.0
        if "outliers"        in corruption_map:
            checks.append("no_outliers");          weights["no_outliers"]          = 1.5
        if "type_errors"     in corruption_map:
            checks.append("correct_types");        weights["correct_types"]        = 1.5
        if "category_noise"  in corruption_map:
            checks.append("normalized_categories"); weights["normalized_categories"] = 1.5
        if "date_format_mix" in corruption_map:
            checks.append("valid_dates");          weights["valid_dates"]          = 1.0
        checks.append("row_retention");            weights["row_retention"]        = 0.5
        return checks, weights

    @staticmethod
    def _build_schema(df: pd.DataFrame, cfg: GeneratorConfig) -> dict[str, str]:
        schema: dict[str, str] = {}
        for col in df.columns:
            try:
                inferred = pd.api.types.infer_dtype(df[col].dropna(), skipna=True)
            except Exception:
                inferred = "string"
            if "int" in inferred or "mixed-integer" in inferred:
                schema[col] = "int"
            elif "float" in inferred:
                schema[col] = "float"
            elif "datetime" in inferred:
                schema[col] = "datetime"
            else:
                schema[col] = "object"
        return schema
