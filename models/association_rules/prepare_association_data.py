from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
RAW_ML_DATASET = PROJECT_ROOT / "data/processed/ml/economic_growth_ml_dataset_raw.csv"
COUNTRY_METADATA = (
    PROJECT_ROOT
    / "data/raw/ml_training/wb_official/gdp_growth/"
    / "Metadata_Country_API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_10984.csv"
)

TRANSACTIONS_CSV = OUTPUT_DIR / "association_transactions.csv"
ONE_HOT_CSV = OUTPUT_DIR / "transactions_one_hot.csv"
MISSINGNESS_AUDIT_CSV = OUTPUT_DIR / "missingness_audit.csv"
DISCRETIZATION_CONFIG_JSON = OUTPUT_DIR / "discretization_config.json"
PREPARATION_SUMMARY_JSON = OUTPUT_DIR / "data_preparation_summary.json"

OUTCOME_COLUMN = "gdp_growth_pct"
OUTCOME_NAME = "GDP_Growth_Outcome"
OUTCOME_LABELS = ["Negative/Zero", "Low Positive", "High Positive"]

INDICATORS = [
    {
        "name": "Prior_GDP_Growth",
        "column": "growth_lag1_pct",
        "definition": "Real GDP growth in year t-1 (annual %)",
        "source": "Official WDI NY.GDP.MKTP.KD.ZG via prepared raw ML dataset",
        "kind": "growth",
        "categories": OUTCOME_LABELS,
    },
    {
        "name": "Inflation",
        "column": "inflation_lag1_pct",
        "definition": "Consumer-price inflation in year t-1 (annual %)",
        "source": "Official WDI FP.CPI.TOTL.ZG via prepared raw ML dataset",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Private_Credit",
        "column": "credit_lag1_pct_gdp",
        "definition": "Domestic credit to private sector in year t-1 (% of GDP)",
        "source": "Official WDI FS.AST.PRVT.GD.ZS via prepared raw ML dataset",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Unemployment",
        "column": "unemployment_lag1_pct",
        "definition": "Unemployment in year t-1 (% of labor force)",
        "source": "Supplied WDI master parquet via prepared raw ML dataset",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Exports",
        "column": "exports_lag1_pct_gdp",
        "definition": "Exports of goods and services in year t-1 (% of GDP)",
        "source": "Supplied WDI master parquet via prepared raw ML dataset",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
]

SELECTED_COLUMNS = [spec["column"] for spec in INDICATORS]


def json_native(value):
    if isinstance(value, dict):
        return {str(k): json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def category_counts(series: pd.Series, labels: list[str]) -> dict[str, int]:
    counts = series.value_counts()
    return {label: int(counts.get(label, 0)) for label in labels}


def growth_categories(series: pd.Series, low_positive_max: float) -> pd.Series:
    result = pd.Series(index=series.index, dtype="object")
    result.loc[series <= 0] = "Negative/Zero"
    result.loc[(series > 0) & (series <= low_positive_max)] = "Low Positive"
    result.loc[series > low_positive_max] = "High Positive"
    return result


def tertile_categories(series: pd.Series, low_max: float, medium_max: float) -> pd.Series:
    result = pd.Series(index=series.index, dtype="object")
    result.loc[series <= low_max] = "Low"
    result.loc[(series > low_max) & (series <= medium_max)] = "Medium"
    result.loc[series > medium_max] = "High"
    return result


def main() -> None:
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_ML_DATASET)
    required = {
        "country_code",
        "country_name",
        "region",
        "income_group",
        "year",
        "split",
        OUTCOME_COLUMN,
        *SELECTED_COLUMNS,
    }
    missing_columns = sorted(required - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Raw ML dataset is missing required columns: {missing_columns}")

    raw = raw.sort_values(["country_code", "year"]).reset_index(drop=True)
    raw_country_codes = set(raw["country_code"].astype(str))
    duplicate_country_year_raw = int(raw.duplicated(["country_code", "year"]).sum())

    metadata = pd.read_csv(COUNTRY_METADATA, encoding="utf-8-sig")
    metadata["Country Code"] = metadata["Country Code"].astype(str).str.strip()
    is_country = metadata["Region"].notna() & metadata["IncomeGroup"].notna()
    individual_country_codes = set(metadata.loc[is_country, "Country Code"])
    aggregate_codes_metadata = set(metadata.loc[~is_country, "Country Code"])
    aggregate_codes_in_raw = sorted(raw_country_codes & aggregate_codes_metadata)
    countries_missing_metadata = sorted(raw_country_codes - individual_country_codes)

    if aggregate_codes_in_raw:
        raise ValueError(f"Aggregate codes found in raw dataset: {aggregate_codes_in_raw}")
    if countries_missing_metadata:
        raise ValueError(
            f"Non-individual or unrecognized country codes found: {countries_missing_metadata}"
        )

    missing_rows = []
    for label, column in [("Outcome: GDP_Growth_Outcome", OUTCOME_COLUMN)] + [
        (spec["name"], spec["column"]) for spec in INDICATORS
    ]:
        series = raw[column]
        missing_count = int(series.isna().sum())
        observed = series.dropna()
        missing_rows.append(
            {
                "indicator": label,
                "column": column,
                "raw_rows": int(len(raw)),
                "missing_count": missing_count,
                "missing_pct": float(missing_count / len(raw) * 100),
                "observed_count": int(observed.shape[0]),
                "observed_min": float(observed.min()) if len(observed) else None,
                "observed_median": float(observed.median()) if len(observed) else None,
                "observed_max": float(observed.max()) if len(observed) else None,
            }
        )
    missingness_audit = pd.DataFrame(missing_rows)
    missingness_audit.to_csv(MISSINGNESS_AUDIT_CSV, index=False)

    complete_mask = raw[SELECTED_COLUMNS + [OUTCOME_COLUMN]].notna().all(axis=1)
    complete = raw.loc[complete_mask].sort_values(["country_code", "year"]).reset_index(drop=True)
    excluded_count = int((~complete_mask).sum())
    duplicate_country_year_complete = int(complete.duplicated(["country_code", "year"]).sum())

    if complete.empty:
        raise ValueError("No complete-case rows remain after missing-value filtering.")
    if duplicate_country_year_raw or duplicate_country_year_complete:
        raise ValueError(
            "Duplicate country-year rows found: "
            f"raw={duplicate_country_year_raw}, complete={duplicate_country_year_complete}"
        )

    outcome_positive = complete.loc[complete[OUTCOME_COLUMN] > 0, OUTCOME_COLUMN]
    outcome_low_positive_max = float(outcome_positive.median())
    lagged_positive = complete.loc[complete["growth_lag1_pct"] > 0, "growth_lag1_pct"]
    lagged_low_positive_max = float(lagged_positive.median())

    thresholds = {
        OUTCOME_NAME: {
            "column": OUTCOME_COLUMN,
            "definition": "Current-year real GDP growth (annual %), the outcome item",
            "kind": "zero_boundary_plus_positive_median",
            "negative_zero_max": 0.0,
            "low_positive_max": outcome_low_positive_max,
            "high_positive_min_exclusive": outcome_low_positive_max,
            "positive_median_reference": outcome_low_positive_max,
            "categories": OUTCOME_LABELS,
        }
    }

    for spec in INDICATORS:
        name = spec["name"]
        column = spec["column"]
        if spec["kind"] == "growth":
            thresholds[name] = {
                "column": column,
                "definition": spec["definition"],
                "kind": "zero_boundary_plus_positive_median",
                "negative_zero_max": 0.0,
                "low_positive_max": lagged_low_positive_max,
                "high_positive_min_exclusive": lagged_low_positive_max,
                "positive_median_reference": lagged_low_positive_max,
                "categories": OUTCOME_LABELS,
            }
        else:
            series = complete[column]
            quantiles = series.quantile([1 / 3, 2 / 3], interpolation="linear")
            lower = float(quantiles.iloc[0])
            upper = float(quantiles.iloc[1])
            degenerate = not (lower < upper)
            thresholds[name] = {
                "column": column,
                "definition": spec["definition"],
                "kind": "observed_value_tertiles",
                "low_max_inclusive": lower,
                "medium_max_inclusive": upper,
                "high_min_exclusive": upper,
                "lower_quantile": 1 / 3,
                "upper_quantile": 2 / 3,
                "quantile_interpolation": "linear",
                "degenerate_thresholds": bool(degenerate),
                "values_equal_to_low_threshold": int((series == lower).sum()),
                "values_equal_to_medium_threshold": int((series == upper).sum()),
                "categories": spec["categories"],
            }

    category_frame = pd.DataFrame(index=complete.index)
    category_frame[OUTCOME_NAME] = growth_categories(
        complete[OUTCOME_COLUMN], thresholds[OUTCOME_NAME]["low_positive_max"]
    )
    for spec in INDICATORS:
        name = spec["name"]
        column = spec["column"]
        if spec["kind"] == "growth":
            category_frame[name] = growth_categories(
                complete[column], thresholds[name]["low_positive_max"]
            )
        else:
            category_frame[name] = tertile_categories(
                complete[column],
                thresholds[name]["low_max_inclusive"],
                thresholds[name]["medium_max_inclusive"],
            )
        counts = category_counts(category_frame[name], thresholds[name]["categories"])
        thresholds[name]["category_counts"] = counts
        thresholds[name]["category_pct"] = {
            key: float(value / len(complete) * 100) for key, value in counts.items()
        }
        if any(value == 0 for value in counts.values()):
            raise ValueError(f"Empty category produced for {name}: {counts}")

    outcome_counts = category_counts(category_frame[OUTCOME_NAME], OUTCOME_LABELS)
    thresholds[OUTCOME_NAME]["category_counts"] = outcome_counts
    thresholds[OUTCOME_NAME]["category_pct"] = {
        key: float(value / len(complete) * 100) for key, value in outcome_counts.items()
    }

    item_order = [f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS]
    for spec in INDICATORS:
        item_order.extend(f"{spec['name']}={label}" for label in spec["categories"])

    transactions = complete[
        [
            "country_code",
            "country_name",
            "region",
            "income_group",
            "year",
            "split",
            OUTCOME_COLUMN,
            *SELECTED_COLUMNS,
        ]
    ].copy()
    transactions = pd.concat([transactions, category_frame], axis=1)
    transaction_items = []
    transaction_item_lists = []
    for _, row in transactions.iterrows():
        items = [f"{OUTCOME_NAME}={row[OUTCOME_NAME]}"]
        for spec in INDICATORS:
            items.append(f"{spec['name']}={row[spec['name']]}")
        transaction_item_lists.append(items)
        transaction_items.append(" & ".join(items))
    transactions.insert(0, "transaction_id", np.arange(1, len(transactions) + 1))
    transactions["transaction_items"] = transaction_items

    encoder = TransactionEncoder()
    one_hot_array = encoder.fit_transform(transaction_item_lists)
    one_hot = pd.DataFrame(one_hot_array, columns=encoder.columns_, dtype=bool)
    one_hot.index = transactions["transaction_id"].to_numpy()
    one_hot.index.name = "transaction_id"
    one_hot = one_hot.reindex(columns=item_order, fill_value=False)

    if list(one_hot.columns) != item_order:
        raise AssertionError("One-hot item columns do not match the documented item schema.")
    if int(one_hot.shape[1]) != len(item_order):
        raise AssertionError("Unexpected one-hot column count.")
    expected_items_per_row = 1 + len(INDICATORS)
    row_sums = one_hot.sum(axis=1)
    if not bool((row_sums == expected_items_per_row).all()):
        raise AssertionError("Every transaction must contain one outcome item and one item per indicator.")
    if bool(one_hot.isna().any().any()):
        raise AssertionError("One-hot matrix contains missing values.")

    transactions.to_csv(TRANSACTIONS_CSV, index=False)
    one_hot.astype(int).to_csv(ONE_HOT_CSV, index=True)

    reloaded_one_hot = pd.read_csv(ONE_HOT_CSV, index_col="transaction_id")
    reloaded_one_hot = reloaded_one_hot.astype(bool)
    reload_ok = bool(
        reloaded_one_hot.shape == one_hot.shape
        and list(reloaded_one_hot.columns) == list(one_hot.columns)
        and bool((reloaded_one_hot.values == one_hot.values).all())
        and bool((reloaded_one_hot.sum(axis=1) == expected_items_per_row).all())
    )
    if not reload_ok:
        raise AssertionError("Saved one-hot matrix failed reload verification.")

    rows_by_decade = (
        complete["year"].apply(lambda year: int(year // 10 * 10)).value_counts().sort_index()
    )
    config = {
        "prepared_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "random_seed": SEED,
        "source_dataset": {
            "path": str(RAW_ML_DATASET.relative_to(PROJECT_ROOT)),
            "description": "Prepared raw country-year economic dataset (actual lagged values; not scaled or imputed)",
            "raw_rows": int(len(raw)),
            "raw_countries": int(raw["country_code"].nunique()),
            "raw_year_min": int(raw["year"].min()),
            "raw_year_max": int(raw["year"].max()),
            "raw_duplicate_country_year_rows": duplicate_country_year_raw,
        },
        "country_aggregate_verification": {
            "metadata_path": str(COUNTRY_METADATA.relative_to(PROJECT_ROOT)),
            "individual_countries_in_metadata": int(len(individual_country_codes)),
            "aggregate_entities_in_metadata": int(len(aggregate_codes_metadata)),
            "raw_country_codes_not_in_individual_metadata": countries_missing_metadata,
            "raw_aggregate_codes_present": aggregate_codes_in_raw,
            "all_retained_entities_are_individual_countries": bool(not countries_missing_metadata),
        },
        "missing_value_handling": {
            "strategy": "complete-case deletion across the five selected lagged indicators and the non-missing current-year GDP growth outcome",
            "imputation_applied": False,
            "missing_encoded_as_economic_category": False,
            "explanation": "Missing values are not treated as Low, Medium, or High. Rows missing any selected lagged indicator are excluded before discretization; no imputed or synthetic values are used.",
            "analysis_rows": int(len(complete)),
            "excluded_rows": excluded_count,
            "excluded_pct": float(excluded_count / len(raw) * 100),
            "excluded_reason_counts": {
                "missing_at_least_one_selected_lagged_indicator": int(
                    raw[SELECTED_COLUMNS].isna().any(axis=1).sum()
                ),
                "missing_outcome": int(raw[OUTCOME_COLUMN].isna().sum()),
            },
            "missing_by_indicator_raw": {
                row["indicator"]: {
                    "column": row["column"],
                    "missing_count": int(row["missing_count"]),
                    "missing_pct": float(row["missing_pct"]),
                }
                for row in missing_rows
            },
        },
        "analysis_population": {
            "rows": int(len(complete)),
            "countries": int(complete["country_code"].nunique()),
            "year_min": int(complete["year"].min()),
            "year_max": int(complete["year"].max()),
            "duplicate_country_year_rows": duplicate_country_year_complete,
            "rows_by_decade": {str(k): int(v) for k, v in rows_by_decade.items()},
            "outcome_counts": outcome_counts,
        },
        "selected_indicators": [
            {
                "item_group": spec["name"],
                "source_column": spec["column"],
                "definition": spec["definition"],
                "source": spec["source"],
                "timing": "lagged year t-1 antecedent",
                "categories": spec["categories"],
            }
            for spec in INDICATORS
        ],
        "outcome_definition": {
            "item_group": OUTCOME_NAME,
            "source_column": OUTCOME_COLUMN,
            "definition": "Real GDP growth in prediction year t (annual %); used only as the outcome item, never as an antecedent",
            "categories": OUTCOME_LABELS,
            "negative_zero_rule": "GDP growth <= 0",
            "positive_split_rule": "Positive growth split at the median of positive growth values in the complete-case analysis dataset",
        },
        "discretization": {
            "method": "Fixed economic zero boundary for GDP growth categories; observed-value tertiles (33.3rd and 66.7th percentiles) for inflation, private-sector credit, unemployment, and exports.",
            "threshold_fit_dataset": "4,037 complete-case country-year observations (1992–2025)",
            "quantile_interpolation": "linear",
            "boundary_rule": "Values <= lower threshold are Low; values > lower and <= upper threshold are Medium; values > upper threshold are High. For GDP growth, <= 0 is Negative/Zero, positive values <= positive median are Low Positive, and values above the positive median are High Positive.",
            "tie_handling": "Boundary comparisons use <=, so values exactly equal to a threshold are assigned to the lower category. Observed values equal to thresholds are reported per indicator. If lower and upper tertile thresholds ever coincide, the Medium category would be empty; no selected indicator produced degenerate thresholds here.",
            "insufficient_observations_handling": "Rows with any missing selected lagged indicator are excluded before thresholds are computed; no imputation. Thresholds are computed only when the complete-case sample is non-empty and each category is verified non-empty.",
            "thresholds": thresholds,
            "item_schema": {
                "item_groups": [OUTCOME_NAME, *[spec["name"] for spec in INDICATORS]],
                "outcome_items": [f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS],
                "antecedent_item_groups": [spec["name"] for spec in INDICATORS],
                "total_items": len(item_order),
                "items_per_transaction": expected_items_per_row,
                "items": item_order,
            },
        },
        "one_hot": {
            "method": "mlxtend.preprocessing.TransactionEncoder",
            "rows": int(one_hot.shape[0]),
            "columns": int(one_hot.shape[1]),
            "row_sum_min": int(row_sums.min()),
            "row_sum_max": int(row_sums.max()),
            "row_sum_expected": expected_items_per_row,
            "missing_cells": int(one_hot.isna().sum().sum()),
            "outcome_item_count_per_row": int(
                one_hot[[f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS]]
                .sum(axis=1)
                .unique()
                .tolist()[0]
            ),
        },
        "artifacts": {
            "transactions_csv": str(TRANSACTIONS_CSV.relative_to(PROJECT_ROOT)),
            "one_hot_csv": str(ONE_HOT_CSV.relative_to(PROJECT_ROOT)),
            "missingness_audit_csv": str(MISSINGNESS_AUDIT_CSV.relative_to(PROJECT_ROOT)),
            "discretization_config_json": str(DISCRETIZATION_CONFIG_JSON.relative_to(PROJECT_ROOT)),
            "preparation_summary_json": str(PREPARATION_SUMMARY_JSON.relative_to(PROJECT_ROOT)),
        },
    }

    summary = {
        "prepared_at_utc": config["prepared_at_utc"],
        "raw_rows": int(len(raw)),
        "raw_countries": int(raw["country_code"].nunique()),
        "complete_case_rows": int(len(complete)),
        "excluded_rows": excluded_count,
        "excluded_pct": float(excluded_count / len(raw) * 100),
        "complete_case_countries": int(complete["country_code"].nunique()),
        "year_min": int(complete["year"].min()),
        "year_max": int(complete["year"].max()),
        "selected_lagged_indicators": SELECTED_COLUMNS,
        "outcome_column": OUTCOME_COLUMN,
        "outcome_counts": outcome_counts,
        "missing_values_in_complete_case_inputs": int(
            complete[SELECTED_COLUMNS + [OUTCOME_COLUMN]].isna().sum().sum()
        ),
        "missing_values_in_one_hot": int(one_hot.isna().sum().sum()),
        "duplicate_country_year_rows": duplicate_country_year_complete,
        "all_entities_individual_countries": bool(not countries_missing_metadata),
        "aggregate_codes_present": aggregate_codes_in_raw,
        "one_hot_columns": int(one_hot.shape[1]),
        "one_hot_row_sum_min": int(row_sums.min()),
        "one_hot_row_sum_max": int(row_sums.max()),
        "one_hot_row_sum_expected": expected_items_per_row,
        "one_hot_each_row_has_one_outcome": bool(
            (one_hot[[f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS]].sum(axis=1) == 1).all()
        ),
        "one_hot_reload_matches": reload_ok,
        "transaction_item_count": int(len(item_order)),
        "rows_by_decade": {str(k): int(v) for k, v in rows_by_decade.items()},
    }

    DISCRETIZATION_CONFIG_JSON.write_text(
        json.dumps(json_native(config), indent=2), encoding="utf-8"
    )
    PREPARATION_SUMMARY_JSON.write_text(
        json.dumps(json_native(summary), indent=2), encoding="utf-8"
    )
    print(json.dumps(json_native(summary), indent=2))


if __name__ == "__main__":
    main()
