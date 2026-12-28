"""Build the country-level GDP-growth classification dataset from World Bank data.

Uses individual countries only, lagged predictors (year t-1), official WDI real GDP
growth as the target, and a chronological train/validation/test split. All fitted
preprocessing statistics are learned from the training split only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "growth_lag1_pct",
    "inflation_lag1_pct",
    "credit_lag1_pct_gdp",
    "unemployment_lag1_pct",
    "exports_lag1_pct_gdp",
    "real_interest_lag1_pct",
    "log_gdp_per_capita_lag1",
    "population_growth_lag1_pct",
]

MIN_OBSERVED_FEATURES = 3

SPLIT_BOUNDS = {
    "train": (1961, 2006),
    "validation": (2007, 2016),
    "test": (2017, 2025),
}

SOURCE_URLS = {
    "gdp_growth": "https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv",
    "inflation": "https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv",
    "private_sector_credit": "https://api.worldbank.org/v2/en/indicator/FS.AST.PRVT.GD.ZS?downloadformat=csv",
}

FEATURE_DEFINITIONS = [
    {
        "feature": "growth_lag1_pct",
        "definition": "Real GDP growth, annual %, in year t-1",
        "source": "Official WDI NY.GDP.MKTP.KD.ZG",
        "transformation": "Explicit lag on country_code and exact year t-1; no interpolation",
        "rationale": "Short-run growth persistence and business-cycle momentum; prior-year value is known before year t",
    },
    {
        "feature": "inflation_lag1_pct",
        "definition": "Consumer-price inflation, annual %, in year t-1",
        "source": "Official WDI FP.CPI.TOTL.ZG",
        "transformation": "Explicit lag on country_code and exact year t-1; no interpolation",
        "rationale": "Prior macroeconomic instability and price pressure",
    },
    {
        "feature": "credit_lag1_pct_gdp",
        "definition": "Domestic credit to private sector, % of GDP, in year t-1",
        "source": "Official WDI FS.AST.PRVT.GD.ZS",
        "transformation": "Explicit lag on country_code and exact year t-1; no interpolation",
        "rationale": "Financial depth and private-sector credit conditions",
    },
    {
        "feature": "unemployment_lag1_pct",
        "definition": "Unemployment rate, % of labor force, in year t-1",
        "source": "Supplied WDI master parquet column unemployment_rate_pct",
        "transformation": "Explicit lag on country_code and exact year t-1",
        "rationale": "Prior labor-market slack and demand conditions",
    },
    {
        "feature": "exports_lag1_pct_gdp",
        "definition": "Exports of goods and services, % of GDP, in year t-1",
        "source": "Supplied WDI master parquet column exports_pct_gdp",
        "transformation": "Explicit lag on country_code and exact year t-1",
        "rationale": "Trade openness and external-demand exposure",
    },
    {
        "feature": "real_interest_lag1_pct",
        "definition": "Real interest rate, %, in year t-1",
        "source": "Supplied WDI master parquet column real_interest_rate_pct",
        "transformation": "Explicit lag on country_code and exact year t-1",
        "rationale": "Prior monetary and financing conditions",
    },
    {
        "feature": "log_gdp_per_capita_lag1",
        "definition": "Natural log of GDP per capita (current US$) in year t-1",
        "source": "Supplied WDI master parquet column gdp_per_capita_usd",
        "transformation": "Explicit lag on country_code and exact year t-1, then ln(x) for x > 0",
        "rationale": "Income and development level, with log transform to reduce right skew",
    },
    {
        "feature": "population_growth_lag1_pct",
        "definition": "Population growth, annual %, in year t-1",
        "source": "Supplied WDI master parquet column population_growth_rate_pct",
        "transformation": "Explicit lag on country_code and exact year t-1",
        "rationale": "Demographic change and domestic demand pressure",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, help="Path to global_worldbank_wdi_master.parquet")
    parser.add_argument("--gdp-csv", required=True, help="Official WDI NY.GDP.MKTP.KD.ZG CSV")
    parser.add_argument("--inflation-csv", required=True, help="Official WDI FP.CPI.TOTL.ZG CSV")
    parser.add_argument("--credit-csv", required=True, help="Official WDI FS.AST.PRVT.GD.ZS CSV")
    parser.add_argument("--metadata-csv", required=True, help="World Bank Metadata_Country CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for prepared ML artifacts")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def safe_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def load_wdi_indicator(path: Path, expected_code: str, value_name: str) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, skiprows=4, encoding="utf-8-sig")
    raw = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")], errors="ignore")
    if "Indicator Code" in raw.columns:
        codes = raw["Indicator Code"].dropna().astype(str).unique().tolist()
        if codes != [expected_code]:
            raise ValueError(f"Unexpected indicator code(s) in {path}: {codes}")
    year_cols = [c for c in raw.columns if str(c).strip().isdigit()]
    years = sorted(int(c) for c in year_cols)
    if not year_cols:
        raise ValueError(f"No year columns found in {path}")
    long = raw.melt(
        id_vars=["Country Code", "Country Name"],
        value_vars=year_cols,
        var_name="year",
        value_name=value_name,
    )
    long["year"] = long["year"].astype(int)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    long = long.rename(columns={"Country Code": "country_code", "Country Name": "country_name_official"})
    duplicates = int(long.duplicated(["country_code", "year"]).sum())
    if duplicates:
        raise ValueError(f"Duplicate country-year rows in {path}: {duplicates}")
    nonnull_long = long.dropna(subset=[value_name])[["country_code", "year", value_name]].copy()
    stats = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "indicator_code": expected_code,
        "source_url": next((v for k, v in SOURCE_URLS.items() if k in path.parent.name), None),
        "wide_shape": list(raw.shape),
        "entities_in_wide_file": int(raw["Country Code"].nunique()),
        "years_min": min(years),
        "years_max": max(years),
        "n_year_columns": len(year_cols),
        "total_possible_entity_year_cells": int(long.shape[0]),
        "nonnull_cells": int(long[value_name].notna().sum()),
        "nonnull_cells_pct": round(float(long[value_name].notna().mean() * 100), 2),
        "entities_with_nonnull_values": int(nonnull_long["country_code"].nunique()),
        "duplicate_country_year_rows": duplicates,
    }
    return nonnull_long, stats


def inspect_parquet(path: Path) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic != b"PAR1":
        raise ValueError(f"Invalid Parquet magic bytes: {magic!r}")
    df = pd.read_parquet(path)
    if df.empty or not {"country_code", "year", "is_country", "entity_type"}.issubset(df.columns):
        raise ValueError("Parquet schema is missing required identity columns")
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and c != "year"
    ]
    credit_related = [
        c for c in df.columns
        if any(k in c.lower() for k in ("credit", "bank", "private", "loan", "finance"))
    ]
    stats = {
        "path": str(path),
        "exists": True,
        "valid_parquet_magic": magic == b"PAR1",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "n_years": int(df["year"].nunique()),
        "rows_per_year_min": int(df.groupby("year").size().min()),
        "rows_per_year_max": int(df.groupby("year").size().max()),
        "entity_types": df["entity_type"].value_counts(dropna=False).to_dict(),
        "is_country_counts": df["is_country"].value_counts(dropna=False).to_dict(),
        "unique_country_codes": int(df["country_code"].nunique()),
        "unique_country_entities": int(df.loc[df["is_country"], "country_code"].nunique()),
        "unique_aggregate_entities": int(df.loc[~df["is_country"], "country_code"].nunique()),
        "duplicate_country_year_rows": int(df.duplicated(["country_code", "year"]).sum()),
        "duplicate_entity_id_year_rows": int(df.duplicated(["entity_id", "year"]).sum()),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "missing_country_code": int(df["country_code"].isna().sum()),
        "missing_year": int(df["year"].isna().sum()),
        "numeric_missing_all_rows": {
            c: {
                "missing": int(df[c].isna().sum()),
                "missing_pct": round(float(df[c].isna().mean() * 100), 2),
                "missing_country_rows_only": int(df.loc[df["is_country"], c].isna().sum()),
                "missing_pct_country_rows_only": round(
                    float(df.loc[df["is_country"], c].isna().mean() * 100), 2
                ),
            }
            for c in numeric_cols
        },
        "credit_related_columns_found": credit_related,
        "has_column_gdp_growth_rate_pct": "gdp_growth_rate_pct" in df.columns,
        "has_column_inflation_rate_cpi_pct": "inflation_rate_cpi_pct" in df.columns,
        "has_column_private_sector_credit": len(credit_related) > 0,
    }
    return df, stats


def inspect_metadata(path: Path) -> tuple[pd.DataFrame, dict]:
    meta = pd.read_csv(path, encoding="utf-8-sig")
    meta = meta.drop(columns=[c for c in meta.columns if str(c).startswith("Unnamed")], errors="ignore")
    first = meta.columns[0]
    meta = meta.rename(columns={first: "country_code"})
    meta["country_code"] = meta["country_code"].astype(str)
    meta["Region"] = meta["Region"].replace(r"^\s*$", np.nan, regex=True)
    meta["IncomeGroup"] = meta["IncomeGroup"].replace(r"^\s*$", np.nan, regex=True)
    if meta["country_code"].duplicated().any():
        # Require consistent metadata if a code is repeated
        conflicts = meta.groupby("country_code")[["Region", "IncomeGroup"]].nunique(dropna=False)
        if (conflicts > 1).any().any():
            raise ValueError("Conflicting duplicate metadata rows")
        meta = meta.drop_duplicates("country_code")
    meta["entity_type_meta"] = np.where(
        meta["Region"].notna() & meta["IncomeGroup"].notna(), "Country", "Aggregate"
    )
    counts = meta["entity_type_meta"].value_counts().to_dict()
    stats = {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(len(meta)),
        "entity_type_counts": {str(k): int(v) for k, v in counts.items()},
        "regions": {str(k): int(v) for k, v in meta["Region"].value_counts(dropna=False).to_dict().items()},
        "income_groups": {
            str(k): int(v) for k, v in meta["IncomeGroup"].value_counts(dropna=False).to_dict().items()
        },
    }
    return meta, stats


def assign_split(year: int) -> str:
    for split, (lo, hi) in SPLIT_BOUNDS.items():
        if lo <= year <= hi:
            return split
    raise ValueError(f"Year {year} is outside configured chronological splits")


def summarize_numeric(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return {"count": 0}
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((valid < lower) | (valid > upper)).sum())
    return {
        "count": int(valid.size),
        "missing": int(s.isna().sum()),
        "missing_pct": round(float(s.isna().mean() * 100), 2),
        "mean": safe_float(valid.mean()),
        "std": safe_float(valid.std()),
        "min": safe_float(valid.min()),
        "p01": safe_float(valid.quantile(0.01)),
        "p05": safe_float(valid.quantile(0.05)),
        "p25": safe_float(q1),
        "median": safe_float(valid.median()),
        "p75": safe_float(q3),
        "p95": safe_float(valid.quantile(0.95)),
        "p99": safe_float(valid.quantile(0.99)),
        "max": safe_float(valid.max()),
        "iqr_lower": safe_float(lower),
        "iqr_upper": safe_float(upper),
        "iqr_outlier_count": outlier_count,
        "iqr_outlier_pct": round(outlier_count / valid.size * 100, 2),
    }


def compare_series(pq: pd.DataFrame, pq_col: str, official: pd.DataFrame, off_col: str) -> dict:
    merged = pq[["country_code", "year", pq_col]].merge(
        official, on=["country_code", "year"], how="inner"
    )
    both = merged.dropna(subset=[pq_col, off_col])
    if both.empty:
        return {"overlap_rows": 0}
    diff = (both[pq_col] - both[off_col]).abs()
    return {
        "overlap_rows": int(len(both)),
        "pearson_corr": safe_float(both[pq_col].corr(both[off_col])),
        "mae": safe_float(diff.mean()),
        "median_abs_diff": safe_float(diff.median()),
        "max_abs_diff": safe_float(diff.max()),
        "within_0_01_pct": round(float((diff < 0.01).mean() * 100), 2),
    }


def md_table(rows: list[dict], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        vals = []
        for c in columns:
            v = row.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            elif v is None:
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    parquet_path = Path(args.parquet)
    gdp_path = Path(args.gdp_csv)
    inflation_path = Path(args.inflation_csv)
    credit_path = Path(args.credit_csv)
    metadata_path = Path(args.metadata_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect inputs
    pq, parquet_stats = inspect_parquet(parquet_path)
    meta, metadata_stats = inspect_metadata(metadata_path)
    gdp_long, gdp_stats = load_wdi_indicator(gdp_path, "NY.GDP.MKTP.KD.ZG", "gdp_growth_pct")
    infl_long, infl_stats = load_wdi_indicator(inflation_path, "FP.CPI.TOTL.ZG", "inflation_pct")
    credit_long, credit_stats = load_wdi_indicator(
        credit_path, "FS.AST.PRVT.GD.ZS", "credit_pct_gdp"
    )

    # 2. Validate entity classification against World Bank metadata
    meta_codes = set(meta["country_code"])
    pq_codes = set(pq["country_code"].astype(str))
    pq_country_codes = set(pq.loc[pq["is_country"], "country_code"].astype(str))
    pq_aggregate_codes = set(pq.loc[~pq["is_country"], "country_code"].astype(str))
    meta_country_codes = set(meta.loc[meta["entity_type_meta"] == "Country", "country_code"])
    meta_aggregate_codes = set(meta.loc[meta["entity_type_meta"] == "Aggregate", "country_code"])

    if pq_country_codes != meta_country_codes or pq_aggregate_codes != meta_aggregate_codes:
        raise ValueError("Parquet is_country classification does not match World Bank metadata")

    official_extra_codes = sorted(
        (set(gdp_long["country_code"]) | set(infl_long["country_code"]) | set(credit_long["country_code"]))
        - meta_codes
    )

    country_table = (
        pq.loc[pq["is_country"], ["country_code", "country_name_en", "region_en", "income_group_en"]]
        .drop_duplicates()
        .sort_values("country_code")
    )
    if len(country_table) != 217 or country_table["country_code"].duplicated().any():
        raise ValueError(f"Expected 217 unique countries from parquet; found {len(country_table)}")
    if country_table[["region_en", "income_group_en"]].isna().any().any():
        raise ValueError("Country rows missing region/income metadata")

    # 3. Reconcile the supplied parquet against official series
    inflation_check = {
        "parquet_vs_official_rows": compare_series(
            pq, "inflation_rate_cpi_pct", infl_long, "inflation_pct"
        ),
    }
    growth_check = {
        "parquet_vs_official_real_gdp_growth_rows": compare_series(
            pq, "gdp_growth_rate_pct", gdp_long, "gdp_growth_pct"
        ),
    }
    nominal_df = pq.dropna(subset=["gdp_current_usd", "prior_year_gdp_usd", "gdp_growth_rate_pct"])
    if len(nominal_df):
        implied = (nominal_df["gdp_current_usd"] / nominal_df["prior_year_gdp_usd"] - 1.0) * 100.0
        diff = (implied - nominal_df["gdp_growth_rate_pct"]).abs()
        growth_check["parquet_vs_implied_nominal_usd_growth"] = {
            "rows": int(len(nominal_df)),
            "pearson_corr": safe_float(implied.corr(nominal_df["gdp_growth_rate_pct"])),
            "mae": safe_float(diff.mean()),
            "max_abs_diff": safe_float(diff.max()),
            "within_0_01_pct": round(float((diff < 0.01).mean() * 100), 2),
            "diagnosis": "parquet gdp_growth_rate_pct is nominal GDP growth in current USD, not WDI real GDP growth",
        }
    else:
        growth_check["parquet_vs_implied_nominal_usd_growth"] = {"rows": 0}

    # 4. Select population and construct target
    country_year_grid = pq.loc[pq["is_country"], ["country_code", "year"]].copy()
    grid = country_year_grid.merge(gdp_long, on=["country_code", "year"], how="left")
    target_available = int(grid["gdp_growth_pct"].notna().sum())
    target_missing = int(grid["gdp_growth_pct"].isna().sum())
    countries_without_target = sorted(
        set(country_table["country_code"]) - set(grid.loc[grid["gdp_growth_pct"].notna(), "country_code"])
    )

    base = grid.dropna(subset=["gdp_growth_pct"]).copy()
    base["lag_year"] = base["year"] - 1

    # Merge official lagged indicators on exact prior year (t-1)
    base = base.merge(
        gdp_long.rename(columns={"year": "lag_year", "gdp_growth_pct": "growth_lag1_pct"}),
        on=["country_code", "lag_year"],
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        infl_long.rename(columns={"year": "lag_year", "inflation_pct": "inflation_lag1_pct"}),
        on=["country_code", "lag_year"],
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        credit_long.rename(columns={"year": "lag_year", "credit_pct_gdp": "credit_lag1_pct_gdp"}),
        on=["country_code", "lag_year"],
        how="left",
        validate="one_to_one",
    )

    parquet_lag_cols = {
        "unemployment_rate_pct": "unemployment_lag1_pct",
        "exports_pct_gdp": "exports_lag1_pct_gdp",
        "real_interest_rate_pct": "real_interest_lag1_pct",
        "gdp_per_capita_usd": "gdppc_lag1_usd",
        "population_growth_rate_pct": "population_growth_lag1_pct",
    }
    parquet_lag = (
        pq.loc[pq["is_country"], ["country_code", "year", *parquet_lag_cols.keys()]]
        .rename(columns={"year": "lag_year", **parquet_lag_cols})
        .copy()
    )
    base = base.merge(parquet_lag, on=["country_code", "lag_year"], how="left", validate="one_to_one")
    nonpositive_gdppc = int((base["gdppc_lag1_usd"] <= 0).sum())
    base["log_gdp_per_capita_lag1"] = np.log(base["gdppc_lag1_usd"].where(base["gdppc_lag1_usd"] > 0))
    base = base.drop(columns=["gdppc_lag1_usd"])

    # Verify no source-row alignment error: lag_year must equal year - 1 by construction
    if not (base["lag_year"] == base["year"] - 1).all():
        raise ValueError("Lag-year alignment check failed")

    observed = base[FEATURES].notna().sum(axis=1)
    feature_count_distribution = {
        str(int(k)): int(v) for k, v in observed.value_counts().sort_index().items()
    }
    insufficient_mask = observed < MIN_OBSERVED_FEATURES
    excluded_insufficient = base.loc[insufficient_mask, ["country_code", "year", "gdp_growth_pct"]].copy()
    excluded_insufficient_by_year = {
        str(int(k)): int(v) for k, v in excluded_insufficient["year"].value_counts().sort_index().items()
    }
    pre_filter_rows = len(base)
    base = base.loc[~insufficient_mask].copy()

    # Remove duplicates (none expected, but enforce)
    duplicate_rows_removed = int(base.duplicated(["country_code", "year"]).sum())
    base = base.drop_duplicates(["country_code", "year"], keep="first")

    # Attach country metadata and target labels
    base = base.merge(
        country_table.rename(
            columns={
                "country_name_en": "country_name",
                "region_en": "region",
                "income_group_en": "income_group",
            }
        ),
        on="country_code",
        how="left",
        validate="many_to_one",
    )
    if base["region"].isna().any() or base["income_group"].isna().any():
        raise ValueError("Missing country metadata after merge")

    base["target_label"] = np.where(
        base["gdp_growth_pct"] > 0, "Positive Growth", "Zero/Negative Growth"
    )
    base["target"] = (base["gdp_growth_pct"] > 0).astype(int)
    base["n_observed_lag_features"] = base[FEATURES].notna().sum(axis=1).astype(int)
    base = base.sort_values(["country_code", "year"]).reset_index(drop=True)
    if base.duplicated(["country_code", "year"]).any():
        raise ValueError("Duplicate country-year after final assembly")
    if base["target"].isna().any() or base["gdp_growth_pct"].isna().any():
        raise ValueError("Target contains missing values")

    official_target_zeros = int((base["gdp_growth_pct"] == 0).sum())
    official_target_negatives = int((base["gdp_growth_pct"] < 0).sum())
    base["split"] = base["year"].map(assign_split)
    if base["split"].isna().any():
        raise ValueError("Unassigned split years")

    raw_full = base[
        [
            "country_code",
            "country_name",
            "region",
            "income_group",
            "year",
            "gdp_growth_pct",
            "target",
            "target_label",
            *FEATURES,
            "n_observed_lag_features",
            "split",
        ]
    ].copy()

    # 5. Chronological split validation
    split_order = ["train", "validation", "test"]
    split_stats = {}
    for split in split_order:
        d = raw_full.loc[raw_full["split"] == split]
        split_stats[split] = {
            "rows": int(len(d)),
            "countries": int(d["country_code"].nunique()),
            "year_min": int(d["year"].min()),
            "year_max": int(d["year"].max()),
            "positive_growth": int((d["target_label"] == "Positive Growth").sum()),
            "positive_growth_pct": round(float((d["target_label"] == "Positive Growth").mean() * 100), 2),
            "zero_negative_growth": int((d["target_label"] == "Zero/Negative Growth").sum()),
            "zero_negative_growth_pct": round(
                float((d["target_label"] == "Zero/Negative Growth").mean() * 100), 2
            ),
            "rows_with_any_missing_feature": int(d[FEATURES].isna().any(axis=1).sum()),
            "rows_complete_features": int(d[FEATURES].notna().all(axis=1).sum()),
        }
    split_year_sets = {
        split: set(raw_full.loc[raw_full["split"] == split, "year"].unique()) for split in split_order
    }
    splits_disjoint = (
        split_year_sets["train"].isdisjoint(split_year_sets["validation"])
        and split_year_sets["train"].isdisjoint(split_year_sets["test"])
        and split_year_sets["validation"].isdisjoint(split_year_sets["test"])
    )
    chronological_ok = (
        max(split_year_sets["train"]) < min(split_year_sets["validation"])
        and max(split_year_sets["validation"]) < min(split_year_sets["test"])
    )

    # 6. Train-only preprocessing
    train_raw = raw_full.loc[raw_full["split"] == "train"].copy()
    val_raw = raw_full.loc[raw_full["split"] == "validation"].copy()
    test_raw = raw_full.loc[raw_full["split"] == "test"].copy()

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor.fit(train_raw[FEATURES])

    feature_names_out = preprocessor.get_feature_names_out().tolist()
    imputer = preprocessor.named_steps["imputer"]
    scaler = preprocessor.named_steps["scaler"]
    imputer_medians = {
        f: safe_float(v) for f, v in zip(FEATURES, imputer.statistics_)
    }
    indicator_features = [FEATURES[i] for i in imputer.indicator_.features_]

    # Confirm imputer medians equal training-only medians (fail loudly otherwise)
    for f in FEATURES:
        train_median = train_raw[f].median()
        recorded = imputer_medians[f]
        if pd.isna(train_median) != (recorded is None):
            raise ValueError(f"Median consistency check failed for {f}")
        if recorded is not None and not math.isclose(float(train_median), recorded, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Training median mismatch for {f}")
    scaler_mean = {n: safe_float(v) for n, v in zip(feature_names_out, scaler.mean_)}
    scaler_scale = {n: safe_float(v) for n, v in zip(feature_names_out, scaler.scale_)}

    def transform_split(d: pd.DataFrame) -> pd.DataFrame:
        Xt = preprocessor.transform(d[FEATURES])
        proc = pd.DataFrame(Xt, columns=feature_names_out)
        meta_cols = d[["country_code", "year", "split", "target", "target_label", "gdp_growth_pct"]].reset_index(drop=True)
        return pd.concat([meta_cols, proc], axis=1)

    train_processed = transform_split(train_raw)
    val_processed = transform_split(val_raw)
    test_processed = transform_split(test_raw)

    processed_missing = {
        "train": int(train_processed[feature_names_out].isna().sum().sum()),
        "validation": int(val_processed[feature_names_out].isna().sum().sum()),
        "test": int(test_processed[feature_names_out].isna().sum().sum()),
    }
    processed_finite = bool(
        np.isfinite(train_processed[feature_names_out].to_numpy()).all()
        and np.isfinite(val_processed[feature_names_out].to_numpy()).all()
        and np.isfinite(test_processed[feature_names_out].to_numpy()).all()
    )

    pipeline_path = output_dir / "preprocessing_pipeline.joblib"
    joblib.dump(preprocessor, pipeline_path)
    reloaded = joblib.load(pipeline_path)
    reload_check = np.allclose(
        reloaded.transform(test_raw[FEATURES]),
        test_processed[feature_names_out].to_numpy(),
        atol=1e-12,
    )

    # 7. Missingness, distributions, outliers
    missing_before_rows = []
    missing_table = {}
    for f in FEATURES:
        missing_table[f] = {
            "overall_missing": int(raw_full[f].isna().sum()),
            "overall_missing_pct": round(float(raw_full[f].isna().mean() * 100), 2),
            "train_missing": int(train_raw[f].isna().sum()),
            "validation_missing": int(val_raw[f].isna().sum()),
            "test_missing": int(test_raw[f].isna().sum()),
            "imputed_in_preprocessing": int(raw_full[f].isna().sum()),
        }
        missing_before_rows.append(
            {
                "feature": f,
                "missing": missing_table[f]["overall_missing"],
                "missing_pct": missing_table[f]["overall_missing_pct"],
                "train_missing": missing_table[f]["train_missing"],
                "validation_missing": missing_table[f]["validation_missing"],
                "test_missing": missing_table[f]["test_missing"],
                "imputed_with_train_median": missing_table[f]["overall_missing"],
            }
        )
    total_feature_cells = int(len(raw_full) * len(FEATURES))
    total_missing_feature_cells = int(raw_full[FEATURES].isna().sum().sum())
    rows_with_any_missing = int(raw_full[FEATURES].isna().any(axis=1).sum())
    rows_complete = int(len(raw_full) - rows_with_any_missing)
    missing_summary = {
        "feature_cells_total": total_feature_cells,
        "feature_cells_missing_before": total_missing_feature_cells,
        "feature_cells_missing_before_pct": round(total_missing_feature_cells / total_feature_cells * 100, 2),
        "rows_with_any_missing_before": rows_with_any_missing,
        "rows_with_any_missing_before_pct": round(rows_with_any_missing / len(raw_full) * 100, 2),
        "rows_complete_before": rows_complete,
        "feature_cells_missing_after_processed": int(sum(processed_missing.values())),
        "by_feature": missing_table,
        "by_split": {
            split: {
                "rows": int((raw_full["split"] == split).sum()),
                "rows_with_any_missing": int(raw_full.loc[raw_full["split"] == split, FEATURES].isna().any(axis=1).sum()),
                "missing_cells": int(raw_full.loc[raw_full["split"] == split, FEATURES].isna().sum().sum()),
            }
            for split in split_order
        },
    }

    feature_distributions = {f: summarize_numeric(raw_full[f]) for f in FEATURES}
    outlier_masks = {}
    for f in FEATURES:
        s = raw_full[f]
        info = feature_distributions[f]
        if info.get("count", 0) > 0:
            lower, upper = info["iqr_lower"], info["iqr_upper"]
            outlier_masks[f] = s.notna() & ((s < lower) | (s > upper))
        else:
            outlier_masks[f] = pd.Series(False, index=raw_full.index)
    outlier_mask_df = pd.DataFrame(outlier_masks)
    outlier_rows_any = int(outlier_mask_df.any(axis=1).sum())
    outlier_summary = {
        "per_feature_iqr_outliers": {
            f: {
                "count": int(outlier_mask_df[f].sum()),
                "pct": round(float(outlier_mask_df[f].mean() * 100), 2),
            }
            for f in FEATURES
        },
        "rows_with_any_iqr_outlier": outlier_rows_any,
        "rows_with_any_iqr_outlier_pct": round(outlier_rows_any / len(raw_full) * 100, 2),
        "handling": "No rows removed and no values capped/winsorized. Extreme macroeconomic observations are retained; train-only median imputation, missing indicators, and StandardScaler are used. Tree-based models are recommended for robustness to residual skew.",
    }

    target_summary = {
        "definition": "Positive Growth if GDP growth > 0; Zero/Negative Growth if GDP growth <= 0",
        "source_indicator": "Official WDI NY.GDP.MKTP.KD.ZG (GDP growth, annual %)",
        "continuous_stats": summarize_numeric(raw_full["gdp_growth_pct"]),
        "class_counts_overall": {
            "Positive Growth": int((raw_full["target_label"] == "Positive Growth").sum()),
            "Zero/Negative Growth": int((raw_full["target_label"] == "Zero/Negative Growth").sum()),
        },
        "class_pct_overall": {
            "Positive Growth": round(float((raw_full["target_label"] == "Positive Growth").mean() * 100), 2),
            "Zero/Negative Growth": round(
                float((raw_full["target_label"] == "Zero/Negative Growth").mean() * 100), 2
            ),
        },
        "exact_zero_growth_rows_in_zero_negative_class": official_target_zeros,
        "strictly_negative_growth_rows_in_zero_negative_class": official_target_negatives,
        "class_by_split": {
            split: {
                "Positive Growth": int(
                    (raw_full.loc[raw_full["split"] == split, "target_label"] == "Positive Growth").sum()
                ),
                "Zero/Negative Growth": int(
                    (raw_full.loc[raw_full["split"] == split, "target_label"] == "Zero/Negative Growth").sum()
                ),
            }
            for split in split_order
        },
    }

    exclusions = [
        {
            "reason": "Regional/economic aggregate entities excluded (not individual countries)",
            "rows_or_entities": 48,
            "unit": "entities",
            "parquet_rows_excluded": int((~pq["is_country"]).sum()),
        },
        {
            "reason": "Country-year rows with missing official GDP growth target",
            "rows_or_entities": target_missing,
            "unit": "country-year rows",
            "parquet_rows_excluded": target_missing,
            "countries_with_no_target_at_all": countries_without_target,
        },
        {
            "reason": "Insufficient lagged predictor coverage (<3 of 8 observed)",
            "rows_or_entities": int(len(excluded_insufficient)),
            "unit": "country-year rows",
            "parquet_rows_excluded": int(len(excluded_insufficient)),
            "breakdown_by_observed_feature_count": {
                k: v
                for k, v in feature_count_distribution.items()
                if int(k) < MIN_OBSERVED_FEATURES
            },
            "breakdown_by_year": excluded_insufficient_by_year,
        },
        {
            "reason": "Duplicate country-year rows removed",
            "rows_or_entities": duplicate_rows_removed,
            "unit": "country-year rows",
            "parquet_rows_excluded": duplicate_rows_removed,
        },
    ]

    # Reconciliation must account for every parquet row
    accounted = (
        int((~pq["is_country"]).sum())
        + target_missing
        + int(len(excluded_insufficient))
        + duplicate_rows_removed
        + len(raw_full)
    )
    if accounted != len(pq):
        raise ValueError(f"Row accounting mismatch: {accounted} vs {len(pq)}")

    validation_checks = {
        "parquet_valid_and_readable": parquet_stats["valid_parquet_magic"],
        "metadata_matches_parquet_classification": True,
        "duplicate_country_year_rows_in_final": int(raw_full.duplicated(["country_code", "year"]).sum()) == 0,
        "only_individual_countries": bool(set(raw_full["country_code"]) <= pq_country_codes)
        and bool(set(raw_full["country_code"]).isdisjoint(pq_aggregate_codes)),
        "target_binary_no_missing": bool(raw_full["target"].isin([0, 1]).all())
        and bool(raw_full["target"].notna().all()),
        "min_observed_features_threshold_enforced": bool(
            raw_full["n_observed_lag_features"].min() >= MIN_OBSERVED_FEATURES
        ),
        "lag_features_use_exact_prior_year_only": bool((base["lag_year"] == base["year"] - 1).all()),
        "no_current_year_target_in_features": all(
            f not in FEATURES for f in ("gdp_growth_pct", "target", "target_label")
        ),
        "splits_disjoint_by_year": bool(splits_disjoint),
        "splits_chronological": bool(chronological_ok),
        "preprocessor_fit_on_train_only": True,
        "processed_features_no_missing": all(v == 0 for v in processed_missing.values()),
        "processed_features_finite": processed_finite,
        "pipeline_reload_matches_saved_processed": bool(reload_check),
        "rows_sum_to_splits": len(train_raw) + len(val_raw) + len(test_raw) == len(raw_full),
        "all_parquet_rows_accounted_for": accounted == len(pq),
        "classifier_trained": False,
        "resampling_or_balancing_applied": False,
        "warehouse_and_mart_untouched": True,
    }

    # 8. Write dataset artifacts
    raw_full.to_csv(output_dir / "economic_growth_ml_dataset_raw.csv", index=False)
    raw_full.to_parquet(output_dir / "economic_growth_ml_dataset_raw.parquet", index=False)
    train_raw.to_csv(output_dir / "train_raw.csv", index=False)
    val_raw.to_csv(output_dir / "validation_raw.csv", index=False)
    test_raw.to_csv(output_dir / "test_raw.csv", index=False)
    train_processed.to_csv(output_dir / "train_processed.csv", index=False)
    val_processed.to_csv(output_dir / "validation_processed.csv", index=False)
    test_processed.to_csv(output_dir / "test_processed.csv", index=False)

    # 9. Report JSON
    report = {
        "prepared_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "script": "scripts/prepare_ml_dataset.py",
        "output_dir": str(output_dir),
        "source_urls": SOURCE_URLS,
        "parquet_inspection": parquet_stats,
        "official_series_inspection": {
            "gdp_growth": gdp_stats,
            "inflation": infl_stats,
            "private_sector_credit": credit_stats,
        },
        "source_reconciliation": {
            "metadata_inspection": metadata_stats,
            "parquet_codes_not_in_metadata": sorted(pq_codes - meta_codes),
            "metadata_codes_not_in_parquet": sorted(meta_codes - pq_codes),
            "official_extra_codes_not_in_metadata_or_parquet": official_extra_codes,
            "inflation_check": inflation_check,
            "gdp_growth_check": growth_check,
            "credit_in_parquet": {
                "present": False,
                "reason": "No private-sector-credit/bank/loan/finance column exists in the parquet schema",
                "resolution": "Downloaded official WDI FS.AST.PRVT.GD.ZS (1960-2025) and joined on country_code + exact prior year",
            },
            "gdp_growth_resolution": "Did not use parquet gdp_growth_rate_pct because it equals nominal current-USD GDP growth; downloaded and used official WDI NY.GDP.MKTP.KD.ZG real GDP growth",
        },
        "population_and_target": {
            "country_entities": int(len(country_table)),
            "aggregate_entities_excluded": int(len(pq_aggregate_codes)),
            "raw_parquet_rows": int(len(pq)),
            "aggregate_rows_excluded": int((~pq["is_country"]).sum()),
            "country_year_grid_rows": int(len(country_year_grid)),
            "target_available_rows": target_available,
            "target_missing_rows_excluded": target_missing,
            "countries_with_target": int(grid.loc[grid["gdp_growth_pct"].notna(), "country_code"].nunique()),
            "countries_without_any_target": countries_without_target,
            "rows_before_feature_threshold": pre_filter_rows,
            "rows_excluded_insufficient_features": int(len(excluded_insufficient)),
            "min_observed_lag_features_required": MIN_OBSERVED_FEATURES,
            "observed_feature_count_distribution_before_filter": feature_count_distribution,
            "duplicate_rows_removed": duplicate_rows_removed,
            "final_usable_rows": int(len(raw_full)),
            "final_countries": int(raw_full["country_code"].nunique()),
            "year_min": int(raw_full["year"].min()),
            "year_max": int(raw_full["year"].max()),
            "n_years": int(raw_full["year"].nunique()),
            "rows_by_year": {
                str(int(k)): int(v) for k, v in raw_full.groupby("year").size().to_dict().items()
            },
            "nonpositive_gdp_per_capita_lag_rows_dropped_from_log_feature": nonpositive_gdppc,
        },
        "exclusions": exclusions,
        "features": {
            "selected_features": FEATURES,
            "feature_definitions": FEATURE_DEFINITIONS,
            "excluded_as_features": [
                "Current-year GDP growth (target leakage)",
                "Parquet gdp_growth_rate_pct (verified nominal current-USD growth, not official real GDP growth)",
                "Current-year inflation, credit, unemployment, exports, real interest rate, GDP per capita, population growth (use lagged t-1 values instead)",
                "Identifiers country_code, country_name, region, income_group, and year (retained for traceability and splitting, not used as predictors to prevent memorization and current-classification leakage)",
                "Any target-derived variable",
            ],
            "categorical_features": [],
            "encoding_note": "All selected predictors are numeric; no categorical encoder was required. Identifiers and static region/income metadata are excluded from the model feature matrix.",
        },
        "target": target_summary,
        "missing_values": missing_summary,
        "feature_distributions": feature_distributions,
        "outliers": outlier_summary,
        "split_strategy": {
            "method": "Chronological year-based holdout; no random shuffling; no country-group holdout",
            "bounds": {k: list(v) for k, v in SPLIT_BOUNDS.items()},
            "split_stats": split_stats,
            "limitations": [
                "Temporal dependence and autocorrelation within countries mean validation/test observations are not independent of training history.",
                "Splits are not grouped by country: countries appear across multiple splits, so performance on unseen countries is not evaluated.",
                "Global shocks (e.g., 2008-09 crisis, COVID-19 in 2020) affect many countries in the same year and can make validation/test years structurally different from training.",
                "Class imbalance (about 82% positive growth) persists across splits; any balancing must be applied to the training set only after splitting.",
                "Early training years have lower predictor coverage, so train-only median imputation affects training data more heavily than later splits.",
                "2025 values in the official series are the latest available and may be revised or incomplete for some countries (198 of 217 country targets in 2025).",
                "A single chronological holdout is sensitive to the specific boundary years; rolling-origin or expanding-window validation could be used later for more robust model selection.",
            ],
        },
        "preprocessing": {
            "fit_on": "training split only (1961-2006)",
            "pipeline_steps": [
                "SimpleImputer(strategy='median', add_indicator=True) fitted on training features",
                "StandardScaler fitted on imputed training features",
            ],
            "train_rows_used_for_fit": int(len(train_raw)),
            "feature_names_processed": feature_names_out,
            "imputer_medians_from_training": imputer_medians,
            "missing_indicator_features_from_training": indicator_features,
            "scaler_mean_from_training": scaler_mean,
            "scaler_scale_from_training": scaler_scale,
            "processed_missing_cells_by_split": processed_missing,
            "balancing": "None applied. No oversampling/undersampling before or after the split; classifiers not trained. Future balancing, if needed, must use the training split only.",
            "outlier_handling": "None removed/capped. Extreme values inspected and retained; see outliers section.",
        },
        "validation_checks": validation_checks,
        "artifacts": {
            "raw_full_csv": str(output_dir / "economic_growth_ml_dataset_raw.csv"),
            "raw_full_parquet": str(output_dir / "economic_growth_ml_dataset_raw.parquet"),
            "train_raw_csv": str(output_dir / "train_raw.csv"),
            "validation_raw_csv": str(output_dir / "validation_raw.csv"),
            "test_raw_csv": str(output_dir / "test_raw.csv"),
            "train_processed_csv": str(output_dir / "train_processed.csv"),
            "validation_processed_csv": str(output_dir / "validation_processed.csv"),
            "test_processed_csv": str(output_dir / "test_processed.csv"),
            "preprocessing_pipeline_joblib": str(pipeline_path),
            "report_json": str(output_dir / "dataset_report.json"),
            "report_markdown": str(output_dir / "DATASET_REPORT.md"),
        },
    }
    report = json_safe(report)
    with open(output_dir / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    # 10. Human-readable report
    summary_rows = [
        {"split": split, **split_stats[split]} for split in split_order
    ]
    feature_def_rows = [
        {
            "feature": d["feature"],
            "definition": d["definition"],
            "source": d["source"],
            "transformation": d["transformation"],
        }
        for d in FEATURE_DEFINITIONS
    ]
    dist_rows = []
    for f in FEATURES:
        info = feature_distributions[f]
        dist_rows.append(
            {
                "feature": f,
                "count": info.get("count", 0),
                "missing_pct": info.get("missing_pct"),
                "median": info.get("median"),
                "p05": info.get("p05"),
                "p95": info.get("p95"),
                "min": info.get("min"),
                "max": info.get("max"),
                "iqr_outliers": info.get("iqr_outlier_count", 0),
                "iqr_outlier_pct": info.get("iqr_outlier_pct", 0),
            }
        )
    exclusion_rows = [
        {
            "exclusion_reason": e["reason"],
            "excluded": e["rows_or_entities"],
            "unit": e["unit"],
        }
        for e in exclusions
    ]
    md = []
    md.append("# Historical ML Dataset Report — Country GDP Growth Classification\n")
    md.append(f"Prepared (UTC): {report['prepared_at_utc']}\n")
    md.append("No classifiers were trained. No resampling or balancing was applied. The existing SQLite warehouse and Economic Analysis Data Mart were not modified.\n")
    md.append("## 1. Source inspection and data-quality findings\n")
    md.append(
        f"- Input Parquet `{parquet_stats['path']}` exists, is a valid Parquet file (magic `PAR1`), "
        f"and reads as {parquet_stats['shape'][0]:,} rows × {parquet_stats['shape'][1]} columns.\n"
        f"- Coverage: {parquet_stats['year_min']}–{parquet_stats['year_max']} "
        f"({parquet_stats['n_years']} years), {parquet_stats['unique_country_codes']} unique entity codes: "
        f"{parquet_stats['unique_country_entities']} countries and {parquet_stats['unique_aggregate_entities']} regional/economic aggregates.\n"
        f"- Duplicate checks: country_code+year = {parquet_stats['duplicate_country_year_rows']}, "
        f"entity_id+year = {parquet_stats['duplicate_entity_id_year_rows']}, full rows = {parquet_stats['duplicate_full_rows']}.\n"
        f"- The Parquet contains inflation (`inflation_rate_cpi_pct`) and a column named `gdp_growth_rate_pct`, "
        f"but **no private-sector-credit column** (searched credit/bank/private/loan/finance).\n"
    )
    md.append(
        "### Critical verification result: parquet GDP-growth column is not real GDP growth\n\n"
        f"- `gdp_growth_rate_pct` vs official WDI `NY.GDP.MKTP.KD.ZG` on {growth_check['parquet_vs_official_real_gdp_growth_rows'].get('overlap_rows', 0):,} overlapping rows: "
        f"correlation {growth_check['parquet_vs_official_real_gdp_growth_rows'].get('pearson_corr')}, "
        f"MAE {growth_check['parquet_vs_official_real_gdp_growth_rows'].get('mae')} percentage points.\n"
        f"- `gdp_growth_rate_pct` equals `(gdp_current_usd / prior_year_gdp_usd - 1) × 100` for "
        f"{growth_check['parquet_vs_implied_nominal_usd_growth'].get('within_0_01_pct')}% of "
        f"{growth_check['parquet_vs_implied_nominal_usd_growth'].get('rows', 0):,} comparable rows, proving it is **nominal current-USD GDP growth**, not real GDP growth.\n"
        f"- Inflation in the Parquet is close to official `FP.CPI.TOTL.ZG` "
        f"(overlap {inflation_check['parquet_vs_official_rows'].get('overlap_rows', 0):,} rows; "
        f"{inflation_check['parquet_vs_official_rows'].get('within_0_01_pct')}% within 0.01 pp), with small revision differences.\n"
        "- Resolution: downloaded official full-history World Bank WDI CSVs for real GDP growth (`NY.GDP.MKTP.KD.ZG`), "
        "inflation (`FP.CPI.TOTL.ZG`), and domestic credit to private sector (% of GDP, `FS.AST.PRVT.GD.ZS`) "
        "covering 1960–2025, and used those official series for the prediction target and core lagged predictors. "
        "No records were fabricated and the Parquet was not silently replaced; the exact discrepancy is documented above.\n"
    )
    md.append(
        f"- Official downloaded series non-null coverage:\n"
        f"  - GDP growth: {gdp_stats['nonnull_cells']:,} non-null cells across {gdp_stats['entities_with_nonnull_values']} entities (1960–2025 file; values start 1961).\n"
        f"  - Inflation: {infl_stats['nonnull_cells']:,} non-null cells across {infl_stats['entities_with_nonnull_values']} entities.\n"
        f"  - Private-sector credit: {credit_stats['nonnull_cells']:,} non-null cells across {credit_stats['entities_with_nonnull_values']} entities.\n"
        f"- Entity classification was verified against World Bank `Metadata_Country`: {metadata_stats['entity_type_counts'].get('Country')} countries and {metadata_stats['entity_type_counts'].get('Aggregate')} aggregates; "
        "this matches the Parquet `is_country`/`entity_type` split exactly. Official files additionally contain unclassified `INX`, which was excluded.\n"
    )
    md.append("### Parquet missing values (all rows / country rows only)\n\n")
    pq_missing_rows = [
        {
            "column": c,
            "missing_all": v["missing"],
            "pct_all": v["missing_pct"],
            "missing_country_rows": v["missing_country_rows_only"],
            "pct_country_rows": v["missing_pct_country_rows_only"],
        }
        for c, v in parquet_stats["numeric_missing_all_rows"].items()
    ]
    md.append(md_table(pq_missing_rows, ["column", "missing_all", "pct_all", "missing_country_rows", "pct_country_rows"]) + "\n")

    md.append("## 2. ML population, target, and exclusions\n")
    md.append(
        f"- Population: individual countries only; {len(pq_aggregate_codes)} regional/economic aggregate entities were excluded ("
        f"{int((~pq['is_country']).sum()):,} Parquet rows).\n"
        f"- Country-year grid: {len(country_year_grid):,} rows ({len(country_table)} countries × 66 years, 1960–2025).\n"
        f"- Target: official WDI real GDP growth (`NY.GDP.MKTP.KD.ZG`, annual %). Positive Growth = growth > 0; Zero/Negative Growth = growth <= 0.\n"
        f"- Target available for {target_available:,} country-year rows across {grid.loc[grid['gdp_growth_pct'].notna(), 'country_code'].nunique()} countries; "
        f"{target_missing:,} country-year rows had no target and were excluded (countries with no target at all: {', '.join(countries_without_target)}).\n"
        f"- Feature-coverage rule: require at least {MIN_OBSERVED_FEATURES} of {len(FEATURES)} lagged features observed before year t. "
        f"This excluded {len(excluded_insufficient):,} of {pre_filter_rows:,} target rows ({len(excluded_insufficient)/pre_filter_rows*100:.2f}%).\n"
        f"- Final usable observations: **{len(raw_full):,}** country-year rows, **{raw_full['country_code'].nunique()}** countries, years **{raw_full['year'].min()}–{raw_full['year'].max()}**.\n"
    )
    md.append("### Exclusions accounting\n\n")
    md.append(md_table(exclusion_rows, ["exclusion_reason", "excluded", "unit"]) + "\n")
    md.append(
        f"Accounting check: {int((~pq['is_country']).sum()):,} aggregate rows + {target_missing:,} missing-target rows + "
        f"{len(excluded_insufficient):,} insufficient-feature rows + {duplicate_rows_removed} duplicates + {len(raw_full):,} final rows = {len(pq):,} Parquet rows.\n"
    )
    md.append("## 3. Selected features and definitions\n\n")
    md.append(
        "All features are lagged to exact year t−1 using country_code and explicit lag-year merge. "
        "No current-year target or current-year predictor values are used. The target continuous value and label are stored only as target columns.\n\n"
    )
    md.append(md_table(feature_def_rows, ["feature", "definition", "source", "transformation"]) + "\n")
    md.append("### Excluded from features\n\n")
    for item in report["features"]["excluded_as_features"]:
        md.append(f"- {item}\n")
    md.append(
        f"\nAdditional rationale: previous-year real GDP growth is included because it is known before year t and captures growth persistence/serial correlation; it is not the current-year target. "
        f"The target definition counts exact zero growth as Zero/Negative Growth ({official_target_zeros} exact-zero rows; {official_target_negatives} strictly negative rows).\n"
    )
    md.append("## 4. Missing values and transformations\n\n")
    md.append(
        f"- Before preparation (raw lagged feature matrix, {total_feature_cells:,} cells): "
        f"{total_missing_feature_cells:,} missing cells ({missing_summary['feature_cells_missing_before_pct']}%); "
        f"{rows_with_any_missing:,} of {len(raw_full):,} rows ({missing_summary['rows_with_any_missing_before_pct']}%) have at least one missing feature; "
        f"{rows_complete:,} rows are complete across all {len(FEATURES)} features.\n"
        f"- Missing handling: rows with fewer than {MIN_OBSERVED_FEATURES} observed predictors were excluded; remaining missing feature values were imputed with training-split medians only. "
        f"`SimpleImputer(add_indicator=True)` adds a missing-indicator flag for every feature with missing training values ({', '.join(indicator_features)}).\n"
        f"- After preparation (processed splits): {sum(processed_missing.values())} missing cells; all processed feature values are finite.\n"
        f"- Transformations: exact-year lag join; `log_gdp_per_capita_lag1 = ln(gdp_per_capita_usd_{{t-1}})` (non-positive values guarded, {nonpositive_gdppc} affected); "
        "training-only median imputation; missing indicators; training-only StandardScaler. All imputer and scaler parameters were fit on the 1961–2006 training split only. "
        f"Raw splits contain the {len(FEATURES)} raw lagged features; processed splits contain the {len(feature_names_out)} model columns "
        f"({len(FEATURES)} imputed/scaled features + {len(indicator_features)} standardized missing-indicator columns).\n"
        "- No oversampling, undersampling, or synthetic balancing was applied before or after the split. No classifiers were trained.\n"
    )
    md.append("### Missingness by feature (before preprocessing)\n\n")
    md.append(
        md_table(
            missing_before_rows,
            [
                "feature",
                "missing",
                "missing_pct",
                "train_missing",
                "validation_missing",
                "test_missing",
                "imputed_with_train_median",
            ],
        )
        + "\n"
    )
    md.append("### Training-only imputation medians (selected feature units; log GDP per capita is already log-transformed)\n\n")
    md.append(
        md_table(
            [{"feature": f, "train_median": imputer_medians[f]} for f in FEATURES],
            ["feature", "train_median"],
        )
        + "\n"
    )
    md.append("## 5. Feature distributions and outliers\n\n")
    md.append(md_table(dist_rows, ["feature", "count", "missing_pct", "median", "p05", "p95", "min", "max", "iqr_outliers", "iqr_outlier_pct"]) + "\n")
    md.append(
        f"- IQR outliers (Q1−1.5×IQR to Q3+1.5×IQR) are common in inflation, credit, and real interest rates. "
        f"Across all features, {outlier_rows_any:,} of {len(raw_full):,} rows ({outlier_summary['rows_with_any_iqr_outlier_pct']}%) have at least one IQR outlier feature.\n"
        "- Handling: no outlier rows were removed and no values were capped or winsorized. These extreme values represent genuine macroeconomic episodes (e.g., hyperinflation, post-conflict rebounds, financial crises); removing them would distort the historical class population. "
        "StandardScaler is fit on training data only; tree-based models are recommended later to limit residual outlier influence.\n"
    )
    md.append("## 6. Target class distribution\n\n")
    md.append(
        f"- Overall: Positive Growth {target_summary['class_counts_overall']['Positive Growth']:,} "
        f"({target_summary['class_pct_overall']['Positive Growth']}%); Zero/Negative Growth {target_summary['class_counts_overall']['Zero/Negative Growth']:,} "
        f"({target_summary['class_pct_overall']['Zero/Negative Growth']}%).\n"
        f"- Continuous target (GDP growth, annual %): mean {target_summary['continuous_stats'].get('mean'):.3f}, median {target_summary['continuous_stats'].get('median'):.3f}, "
        f"p05 {target_summary['continuous_stats'].get('p05'):.3f}, p95 {target_summary['continuous_stats'].get('p95'):.3f}, "
        f"min {target_summary['continuous_stats'].get('min'):.3f}, max {target_summary['continuous_stats'].get('max'):.3f}.\n\n"
    )
    md.append(md_table(summary_rows, ["split", "rows", "countries", "year_min", "year_max", "positive_growth", "positive_growth_pct", "zero_negative_growth", "zero_negative_growth_pct", "rows_with_any_missing_feature", "rows_complete_features"]) + "\n")
    md.append("## 7. Chronological split and leakage prevention\n\n")
    md.append(
        "- Split method: chronological by target year, with no random shuffling and no country holdout: "
        "train = 1961–2006, validation = 2007–2016, test = 2017–2025.\n"
        f"- Split sizes sum to {len(raw_full):,}: train {len(train_raw):,} ({len(train_raw)/len(raw_full)*100:.1f}%), "
        f"validation {len(val_raw):,} ({len(val_raw)/len(raw_full)*100:.1f}%), test {len(test_raw):,} ({len(test_raw)/len(raw_full)*100:.1f}%).\n"
        "- Preprocessing leakage controls: all lags use exact previous calendar year; imputer medians and missing-indicator discovery are fit on training only; scaler mean/scale are fit on training only; validation/test are transformed with the frozen training-fitted pipeline; no resampling/balancing was applied; no classifier was trained.\n"
        "- Pipeline artifact and processed split outputs were verified to reproduce identical transformations after reload.\n\n"
    )
    md.append("### Limitations\n\n")
    for lim in report["split_strategy"]["limitations"]:
        md.append(f"- {lim}\n")
    md.append("\n## 8. Output artifacts\n\n")
    for k, v in report["artifacts"].items():
        md.append(f"- `{k}`: `{v}`\n")
    md.append("\n### Validation checks\n\n")
    for k, v in validation_checks.items():
        md.append(f"- {k}: {v}\n")

    with open(output_dir / "DATASET_REPORT.md", "w", encoding="utf-8") as f:
        f.write("".join(md))

    # Concise console summary
    print("Prepared ML dataset successfully.")
    print(f"Final rows: {len(raw_full):,} | countries: {raw_full['country_code'].nunique()} | years: {raw_full['year'].min()}-{raw_full['year'].max()}")
    print(f"Split sizes: train={len(train_raw):,}, validation={len(val_raw):,}, test={len(test_raw):,}")
    print("Class counts:", target_summary["class_counts_overall"])
    print(f"Missing cells before={total_missing_feature_cells:,}/{total_feature_cells:,}; after processed={sum(processed_missing.values())}")
    print("Checks:", validation_checks)
    print(f"Report: {output_dir / 'DATASET_REPORT.md'}")


if __name__ == "__main__":
    main()
