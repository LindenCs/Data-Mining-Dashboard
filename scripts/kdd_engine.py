"""Execution-scoped KDD engine for the World Bank economic growth dashboard.

The engine operates only on the three uploaded dataset payloads. It validates
their contents, runs the complete KDD workflow, reuses the saved classification
pipeline/models for inference only, and mines association rules freshly with
mlxtend Apriori. Development reference artifacts are read-only inputs for model
and methodology reuse; no saved evaluation metrics or association rules are
loaded into dashboard results.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
CLASSIFICATION_DIR = PROJECT_ROOT / "models" / "growth_classification"
DATABASE_DIR = PROJECT_ROOT / "database"

SEED = 42
TRAIN_YEAR_MAX = 2006
VALIDATION_YEAR_MAX = 2016

RAW_FEATURES = [
    "growth_lag1_pct",
    "inflation_lag1_pct",
    "credit_lag1_pct_gdp",
    "unemployment_lag1_pct",
    "exports_lag1_pct_gdp",
    "real_interest_lag1_pct",
    "log_gdp_per_capita_lag1",
    "population_growth_lag1_pct",
]

HISTORICAL_COLUMNS = [
    "country_code",
    "country_name",
    "region",
    "income_group",
    "year",
    "gdp_growth_pct",
    "target",
    "target_label",
    "growth_lag1_pct",
    "inflation_lag1_pct",
    "credit_lag1_pct_gdp",
    "unemployment_lag1_pct",
    "exports_lag1_pct_gdp",
    "real_interest_lag1_pct",
    "log_gdp_per_capita_lag1",
    "population_growth_lag1_pct",
    "n_observed_lag_features",
    "split",
]

NUMERIC_HISTORICAL_COLUMNS = [
    "year",
    "gdp_growth_pct",
    "target",
    "growth_lag1_pct",
    "inflation_lag1_pct",
    "credit_lag1_pct_gdp",
    "unemployment_lag1_pct",
    "exports_lag1_pct_gdp",
    "real_interest_lag1_pct",
    "log_gdp_per_capita_lag1",
    "population_growth_lag1_pct",
    "n_observed_lag_features",
]

OUTCOME_COLUMN = "gdp_growth_pct"
OUTCOME_NAME = "GDP_Growth_Outcome"
OUTCOME_LABELS = ["Negative/Zero", "Low Positive", "High Positive"]
OUTCOME_ITEMS = [f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS]

ASSOCIATION_INDICATORS = [
    {
        "name": "Prior_GDP_Growth",
        "column": "growth_lag1_pct",
        "definition": "Real GDP growth in year t-1 (annual %)",
        "kind": "growth",
        "categories": OUTCOME_LABELS,
    },
    {
        "name": "Inflation",
        "column": "inflation_lag1_pct",
        "definition": "Consumer-price inflation in year t-1 (annual %)",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Private_Credit",
        "column": "credit_lag1_pct_gdp",
        "definition": "Domestic credit to private sector in year t-1 (% of GDP)",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Unemployment",
        "column": "unemployment_lag1_pct",
        "definition": "Unemployment in year t-1 (% of labor force)",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
    {
        "name": "Exports",
        "column": "exports_lag1_pct_gdp",
        "definition": "Exports of goods and services in year t-1 (% of GDP)",
        "kind": "tertile",
        "categories": ["Low", "Medium", "High"],
    },
]
ASSOCIATION_COLUMNS = [spec["column"] for spec in ASSOCIATION_INDICATORS]

MIN_SUPPORT = 0.015
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.20

ROLE_SPECS = {
    "historical": {
        "label": "Historical economic growth country-year dataset",
        "short_label": "Historical dataset",
        "description": "Prepared historical country-year economic dataset used for classification and association-rule mining (11,250 rows, 214 countries, 1961–2025).",
    },
    "inflation": {
        "label": "World Bank WDI inflation series (FP.CPI.TOTL.ZG)",
        "short_label": "Inflation series",
        "description": "Full-history official WDI consumer-price inflation series (wide format, 1960–2025).",
    },
    "private_sector_credit": {
        "label": "World Bank WDI private-sector credit series (FS.AST.PRVT.GD.ZS)",
        "short_label": "Private-sector credit series",
        "description": "Full-history official WDI domestic credit to private sector series (wide format, 1960–2025).",
    },
}

WDI_EXPECTED = {
    "inflation": {
        "code": "FP.CPI.TOTL.ZG",
        "indicator_label": "Inflation, consumer prices (annual %)",
        "min_nonnull": 5000,
    },
    "private_sector_credit": {
        "code": "FS.AST.PRVT.GD.ZS",
        "indicator_label": "Domestic credit to private sector (% of GDP)",
        "min_nonnull": 5000,
    },
}
WDI_UNSUPPORTED_CODES = {
    "NY.GDP.MKTP.KD.ZG": (
        "official GDP Growth (NY.GDP.MKTP.KD.ZG); that series is already incorporated in the "
        "historical prepared dataset, so the separate GDP growth WDI file is not one of the "
        "three required uploads"
    )
}

MODEL_LABELS = {
    "baseline_majority": "Majority baseline",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
CLASS_NAMES = ["Zero/Negative Growth", "Positive Growth"]
CLASS_LABELS = {0: "Zero/Negative Growth", 1: "Positive Growth"}
SPLIT_LABELS = {"train": "Training", "validation": "Validation", "test": "Test"}

MART_MEASURES = ["GDP Growth", "Inflation", "Private Sector Credit"]

MART_SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS Dim_Year (
        Year INTEGER PRIMARY KEY,
        CHECK (Year BETWEEN 1960 AND 2025)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Dim_Country (
        Country_Code TEXT PRIMARY KEY,
        Country_Name TEXT NOT NULL,
        Region TEXT,
        Income_Group TEXT,
        Entity_Type TEXT NOT NULL CHECK (Entity_Type IN ('Country', 'Aggregate', 'Unknown'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Fact_Economic_Indicators (
        Country_Code TEXT NOT NULL,
        Year INTEGER NOT NULL,
        GDP_Growth REAL,
        Inflation REAL,
        Private_Sector_Credit REAL,
        PRIMARY KEY (Country_Code, Year),
        FOREIGN KEY (Country_Code) REFERENCES Dim_Country (Country_Code),
        FOREIGN KEY (Year) REFERENCES Dim_Year (Year)
    )
    """,
    "CREATE INDEX IF NOT EXISTS IDX_Fact_Economic_Indicators_Year ON Fact_Economic_Indicators (Year)",
    """
    CREATE VIEW IF NOT EXISTS VW_Country_Economic_Indicators AS
    SELECT f.Country_Code, c.Country_Name, c.Region, c.Income_Group, f.Year,
           f.GDP_Growth, f.Inflation, f.Private_Sector_Credit
    FROM Fact_Economic_Indicators AS f
    JOIN Dim_Country AS c ON c.Country_Code = f.Country_Code
    JOIN Dim_Year AS y ON y.Year = f.Year
    WHERE c.Entity_Type = 'Country'
    """,
    """
    CREATE VIEW IF NOT EXISTS VW_Regional_Economic_Indicators AS
    SELECT f.Country_Code, c.Country_Name, c.Region, c.Income_Group, f.Year,
           f.GDP_Growth, f.Inflation, f.Private_Sector_Credit
    FROM Fact_Economic_Indicators AS f
    JOIN Dim_Country AS c ON c.Country_Code = f.Country_Code
    JOIN Dim_Year AS y ON y.Year = f.Year
    WHERE c.Entity_Type = 'Aggregate'
    """,
]

FEATURE_DEFINITIONS = [
    ("growth_lag1_pct", "Real GDP growth in year t-1 (annual %)", "Previous-year growth persistence and business-cycle momentum."),
    ("inflation_lag1_pct", "Consumer-price inflation in year t-1 (annual %)", "Prior price pressure and macroeconomic instability."),
    ("credit_lag1_pct_gdp", "Domestic credit to private sector in year t-1 (% of GDP)", "Financial depth and private-credit conditions."),
    ("unemployment_lag1_pct", "Unemployment rate in year t-1 (% of labor force)", "Labor-market slack and demand conditions."),
    ("exports_lag1_pct_gdp", "Exports of goods and services in year t-1 (% of GDP)", "Trade openness and external-demand exposure."),
    ("real_interest_lag1_pct", "Real interest rate in year t-1 (%)", "Monetary and financing conditions."),
    ("log_gdp_per_capita_lag1", "Natural log of GDP per capita in year t-1", "Income and development level."),
    ("population_growth_lag1_pct", "Population growth in year t-1 (annual %)", "Demographic change and domestic demand pressure."),
]


class DatasetValidationError(ValueError):
    """Raised when uploaded dataset contents do not satisfy the required spec."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def decode_text(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252")


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).strip() for column in result.columns]
    empty_unnamed = [
        column
        for column in result.columns
        if re.fullmatch(r"Unnamed:\s*\d+", column) and result[column].isna().all()
    ]
    if empty_unnamed:
        result = result.drop(columns=empty_unnamed)
    return result


def read_historical_frame(content: bytes, filename: str = "") -> pd.DataFrame:
    lower_name = (filename or "").lower()
    if lower_name.endswith(".parquet") or content[:4] == b"PAR1":
        try:
            frame = pd.read_parquet(io.BytesIO(content))
        except Exception as error:
            raise DatasetValidationError(f"Could not read Parquet content: {error}") from error
    else:
        text = decode_text(content)
        try:
            frame = pd.read_csv(io.StringIO(text), na_values=["..", ""], keep_default_na=True)
        except Exception as error:
            raise DatasetValidationError(f"Could not parse file as CSV: {error}") from error
    return normalize_columns(frame)


def find_wdi_header_row(text: str):
    for index, row in enumerate(csv.reader(io.StringIO(text))):
        normalized = [str(value).strip() for value in row]
        if "Country Name" in normalized and "Country Code" in normalized:
            return index
        if index > 50:
            break
    return None


def read_wdi_wide_frame(content: bytes) -> pd.DataFrame:
    text = decode_text(content)
    header_row = find_wdi_header_row(text)
    if header_row is None:
        raise DatasetValidationError(
            "Not a World Bank WDI CSV: could not find the 'Country Name'/'Country Code' header row."
        )
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            skiprows=header_row,
            na_values=["..", ""],
            keep_default_na=True,
        )
    except Exception as error:
        raise DatasetValidationError(f"Could not parse World Bank WDI CSV: {error}") from error
    frame = normalize_columns(frame)
    for column in year_columns(frame):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def year_columns(frame: pd.DataFrame) -> list[str]:
    return [str(column).strip() for column in frame.columns if re.fullmatch(r"\d{4}", str(column).strip())]


def _profile_from_frame(frame: pd.DataFrame) -> dict:
    years = [int(year) for year in year_columns(frame)]
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "year_count": len(years),
    }


def _validate_historical_frame(frame: pd.DataFrame) -> tuple[list[str], dict]:
    errors: list[str] = []
    missing_columns = [column for column in HISTORICAL_COLUMNS if column not in frame.columns]
    if missing_columns:
        errors.append(
            "Missing required historical dataset column(s): " + ", ".join(missing_columns)
        )
        return errors, {}

    working = frame.copy()
    for column in NUMERIC_HISTORICAL_COLUMNS:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    for column in ["country_code", "country_name", "region", "income_group", "target_label", "split"]:
        working[column] = working[column].astype("string").str.strip()

    rows = int(len(working))
    if rows < 5000:
        errors.append(f"Historical dataset has only {rows:,} rows; expected the full historical dataset (about 11,250 rows).")

    codes = working["country_code"].dropna()
    invalid_codes = sorted(
        set(codes[~codes.str.fullmatch(r"[A-Z]{3}")].astype(str).tolist())
    )
    if invalid_codes:
        errors.append(
            "Invalid country/entity code(s) in historical dataset: " + ", ".join(invalid_codes[:10])
        )
    countries = int(working["country_code"].nunique(dropna=True))
    if countries < 150:
        errors.append(f"Historical dataset covers only {countries} entities; expected the full country panel (~214 countries).")

    numeric_year = working["year"]
    if numeric_year.isna().any():
        errors.append("Historical dataset contains missing or non-numeric year values.")
    else:
        year_min = int(numeric_year.min())
        year_max = int(numeric_year.max())
        if year_min > 1961 or year_max < 2020 or (year_max - year_min) < 50:
            errors.append(
                f"Historical dataset temporal coverage {year_min}–{year_max} is too short; expected historical coverage from 1961 through at least 2020."
            )
        if numeric_year.between(1900, 2100).all() is False:
            errors.append("Historical dataset contains out-of-range year values.")

    duplicates = int(working.duplicated(["country_code", "year"]).sum())
    if duplicates:
        errors.append(f"Historical dataset contains {duplicates} duplicate country-year rows; expected a unique country-year panel.")

    target = working["target"]
    invalid_target = int((~target.isin([0, 1])).sum())
    if invalid_target:
        errors.append(f"Historical target column has {invalid_target} row(s) outside binary values {0, 1}.")

    label_mismatch = int(
        (
            ~(
                ((working["target"] == 1) & (working["target_label"] == "Positive Growth"))
                | ((working["target"] == 0) & (working["target_label"] == "Zero/Negative Growth"))
            )
        ).sum()
    )
    if label_mismatch:
        errors.append(f"Historical target label disagrees with binary target on {label_mismatch} row(s).")

    outcome = working["gdp_growth_pct"]
    if int(outcome.isna().sum()) > 0:
        errors.append(f"Historical outcome gdp_growth_pct has {int(outcome.isna().sum())} missing value(s).")
    sign_mismatch = int(
        (
            ((outcome > 0) & (working["target"] != 1))
            | ((outcome <= 0) & (working["target"] != 0))
        ).sum()
    )
    if sign_mismatch:
        errors.append(f"Historical target disagrees with outcome sign on {sign_mismatch} row(s).")

    for column in ["country_name", "region", "income_group"]:
        missing_ids = int(working[column].isna().sum())
        if missing_ids:
            errors.append(f"Historical dataset has {missing_ids} missing value(s) in identifier attribute '{column}'.")

    valid_split_values = {"train", "validation", "test"}
    if not set(working["split"].dropna().unique()).issubset(valid_split_values):
        errors.append("Historical split column contains values other than train/validation/test.")

    if errors:
        return errors, {}

    profile = {
        "rows": rows,
        "columns": int(frame.shape[1]),
        "countries": countries,
        "year_min": int(numeric_year.min()),
        "year_max": int(numeric_year.max()),
        "target_positive": int((working["target"] == 1).sum()),
        "target_zero_negative": int((working["target"] == 0).sum()),
        "duplicate_country_year": 0,
    }
    return errors, profile


def _validate_wdi_frame(frame: pd.DataFrame, role: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    spec = WDI_EXPECTED[role]
    required = {"Country Name", "Country Code", "Indicator Code"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        errors.append("WDI file is missing required column(s): " + ", ".join(missing_columns))
        return errors, {}

    years = year_columns(frame)
    numeric_years = sorted(int(year) for year in years)
    if len(numeric_years) < 50 or not numeric_years or numeric_years[0] > 1960 or numeric_years[-1] < 2020:
        errors.append(
            f"WDI {role} file has insufficient historical year coverage "
            f"({numeric_years[0] if numeric_years else 'none'}–{numeric_years[-1] if numeric_years else 'none'}, "
            f"{len(numeric_years)} year columns). Expected full history 1960–2025."
        )

    codes = (
        frame["Indicator Code"].dropna().astype(str).str.strip().unique().tolist()
        if "Indicator Code" in frame.columns
        else []
    )
    if spec["code"] not in codes:
        if codes and all(code in WDI_UNSUPPORTED_CODES for code in codes):
            explained = "; ".join(WDI_UNSUPPORTED_CODES[code] for code in codes)
            errors.append(f"Indicator identity mismatch: this file contains {explained}.")
        else:
            errors.append(
                f"Indicator identity mismatch: expected indicator code {spec['code']} "
                f"({spec['indicator_label']}), found {codes[:5] if codes else 'none'}."
            )
    unexpected_codes = [code for code in codes if code != spec["code"]]
    if spec["code"] in codes and unexpected_codes:
        errors.append("WDI file mixes indicator codes: " + ", ".join(unexpected_codes[:5]))

    country_codes = frame["Country Code"].astype("string").str.strip()
    if int(country_codes.isna().sum()) or int((country_codes == "").sum()):
        errors.append("WDI file contains missing Country Code values.")
    valid_codes = country_codes.dropna()
    invalid_codes = sorted(set(valid_codes[~valid_codes.str.fullmatch(r"[A-Z0-9]{3}")].astype(str).tolist()))
    if invalid_codes:
        errors.append("WDI file contains invalid entity codes: " + ", ".join(invalid_codes[:10]))
    duplicate_entities = int(country_codes.duplicated().sum())
    if duplicate_entities:
        errors.append(f"WDI file contains {duplicate_entities} duplicate Country Code row(s).")

    rows = int(len(frame))
    if rows < 200 or rows > 400:
        errors.append(f"WDI file has {rows} entity rows; expected the full World Bank entity list (~266 rows).")

    non_null_values = int(frame[years].notna().sum().sum()) if years else 0
    if non_null_values < spec["min_nonnull"]:
        errors.append(
            f"WDI {role} file contains only {non_null_values:,} non-missing numeric values; "
            f"expected at least {spec['min_nonnull']:,} for the full-history series."
        )

    if errors:
        return errors, {}

    profile = {
        "rows": rows,
        "columns": int(frame.shape[1]),
        "entities": int(country_codes.nunique()),
        "year_min": numeric_years[0],
        "year_max": numeric_years[-1],
        "year_count": len(numeric_years),
        "indicator_code": spec["code"],
        "indicator_name": spec["indicator_label"],
        "non_null_values": non_null_values,
    }
    return errors, profile


def inspect_uploaded_file(filename: str, content: bytes) -> dict:
    """Identify and validate one uploaded payload solely from its contents."""
    info = {
        "name": filename,
        "size": len(content),
        "sha256": sha256_bytes(content),
        "role": None,
        "status": "rejected",
        "errors": [],
        "profile": {},
        "summary": "",
    }
    if not content:
        info["errors"] = ["The uploaded file is empty."]
        return info

    lower_name = (filename or "").lower()
    is_parquet = lower_name.endswith(".parquet") or content[:4] == b"PAR1"
    try:
        if not is_parquet:
            text = decode_text(content)
            has_wdi_header = find_wdi_header_row(text) is not None
        else:
            text = ""
            has_wdi_header = False

        if has_wdi_header:
            frame = read_wdi_wide_frame(content)
            code_values = (
                frame["Indicator Code"].dropna().astype(str).str.strip().unique().tolist()
                if "Indicator Code" in frame.columns
                else []
            )
            matched_role = None
            for role, spec in WDI_EXPECTED.items():
                if spec["code"] in code_values:
                    matched_role = role
                    break
            if matched_role is None:
                if code_values and all(code in WDI_UNSUPPORTED_CODES for code in code_values):
                    info["role"] = "unsupported_gdp_growth"
                    info["errors"] = [
                        "This file is " + WDI_UNSUPPORTED_CODES[code_values[0]] + "."
                    ]
                    info["profile"] = _profile_from_frame(frame)
                    return info
                info["role"] = "unexpected_wdi_indicator"
                info["errors"] = [
                    "Unrecognized World Bank indicator code(s): "
                    + (", ".join(code_values[:5]) if code_values else "none")
                    + ". Required indicator codes are FP.CPI.TOTL.ZG and FS.AST.PRVT.GD.ZS."
                ]
                info["profile"] = _profile_from_frame(frame)
                return info
            info["role"] = matched_role
            errors, profile = _validate_wdi_frame(frame, matched_role)
            info["errors"] = errors
            info["profile"] = profile
            if errors:
                return info
            info["status"] = "valid"
            info["summary"] = (
                f"Official WDI {profile['indicator_code']} series: {profile['rows']} entities × "
                f"{profile['year_count']} years ({profile['year_min']}–{profile['year_max']}); "
                f"{profile['non_null_values']:,} non-missing indicator values."
            )
            return info
        else:
            frame = read_historical_frame(content, filename)
            columns = set(frame.columns)
            if {"Country Name", "Country Code"}.issubset(columns) and "Indicator Code" in columns:
                info["role"] = "unexpected_wdi_format"
                info["errors"] = [
                    "File has a World Bank WDI wide structure but its header could not be identified as one of the required indicators."
                ]
                return info
            info["role"] = "historical"
            errors, profile = _validate_historical_frame(frame)
            info["errors"] = errors
            info["profile"] = profile
            if errors:
                return info
            info["status"] = "valid"
            info["summary"] = (
                f"Historical prepared panel: {profile['rows']:,} country-year records, "
                f"{profile['countries']} countries, {profile['year_min']}–{profile['year_max']}, "
                f"{profile['columns']} attributes, {profile['duplicate_country_year']} duplicate keys."
            )
            return info
    except DatasetValidationError as error:
        info["errors"] = [str(error)]
        return info
    except Exception as error:
        info["errors"] = [f"Could not inspect uploaded content: {error}"]
        return info


def validate_uploads(uploaded_files) -> dict:
    """Validate a list of uploaded file objects or (name, bytes) tuples."""
    files_info = []
    for item in uploaded_files or []:
        if isinstance(item, tuple) and len(item) == 2:
            name, content = item
            if isinstance(content, str):
                content = content.encode("utf-8")
        else:
            name = getattr(item, "name", "uploaded_file")
            content = item.getvalue() if hasattr(item, "getvalue") else bytes(item)
        files_info.append(inspect_uploaded_file(name, content))

    roles = {role: [] for role in ROLE_SPECS}
    unknown_files = []
    for info in files_info:
        if info["role"] in roles:
            roles[info["role"]].append(info)
        else:
            unknown_files.append(info)

    errors = []
    role_status = {}
    for role, spec in ROLE_SPECS.items():
        matches = roles[role]
        if len(matches) == 1:
            match = matches[0]
            valid = match["status"] == "valid"
            role_status[role] = {
                "role": role,
                "label": spec["label"],
                "short_label": spec["short_label"],
                "description": spec["description"],
                "provided": True,
                "valid": valid,
                "file": match,
                "errors": match["errors"],
            }
            if not valid:
                errors.append(f"{spec['short_label']}: " + "; ".join(match["errors"]))
        elif len(matches) > 1:
            role_status[role] = {
                "role": role,
                "label": spec["label"],
                "short_label": spec["short_label"],
                "description": spec["description"],
                "provided": True,
                "valid": False,
                "file": None,
                "errors": ["Multiple uploaded files match this required dataset."],
            }
            errors.append(
                f"{spec['short_label']}: multiple uploaded files match this required dataset: "
                + ", ".join(match["name"] for match in matches)
            )
        else:
            role_status[role] = {
                "role": role,
                "label": spec["label"],
                "short_label": spec["short_label"],
                "description": spec["description"],
                "provided": False,
                "valid": False,
                "file": None,
                "errors": [],
            }

    for info in unknown_files:
        msg = f"{info['name']}: " + "; ".join(info["errors"] or ["unrecognized dataset"])
        errors.append(msg)

    file_count = len(files_info)
    if file_count > 3:
        errors.append(
            f"Uploaded {file_count} files; upload exactly the three required official datasets."
        )

    all_roles_present = all(role_status[role]["provided"] for role in ROLE_SPECS)
    all_roles_valid = all(role_status[role]["valid"] for role in ROLE_SPECS)
    all_valid = (
        file_count == 3
        and all_roles_present
        and all_roles_valid
        and len(unknown_files) == 0
        and not errors
    )

    signature_parts = sorted((info["name"], info["sha256"]) for info in files_info)
    signature = hashlib.sha256(
        json.dumps(signature_parts, ensure_ascii=True).encode("utf-8")
    ).hexdigest() if signature_parts else None
    content_manifest = [
        {
            "name": info["name"],
            "sha256": info["sha256"],
            "size": info["size"],
            "role": info["role"],
            "status": info["status"],
        }
        for info in files_info
    ]

    return {
        "file_count": file_count,
        "files": files_info,
        "roles": role_status,
        "errors": errors,
        "all_roles_present": all_roles_present,
        "all_roles_valid": all_roles_valid,
        "all_valid": all_valid,
        "signature": signature,
        "content_manifest": content_manifest,
    }


def resolve_uploaded_payloads(uploaded_files, validation: dict | None = None) -> dict:
    """Return validated role -> (filename, content) payloads."""
    validation = validation or validate_uploads(uploaded_files)
    if not validation["all_valid"]:
        raise DatasetValidationError(
            "All three official datasets must pass validation before processing: "
            + "; ".join(validation["errors"])
        )
    payloads = {}
    for role in ROLE_SPECS:
        info = validation["roles"][role]["file"]
        content = None
        for item in uploaded_files:
            if isinstance(item, tuple) and len(item) == 2:
                name, raw = item
                if isinstance(raw, str):
                    raw = raw.encode("utf-8")
            else:
                name = getattr(item, "name", "uploaded_file")
                raw = item.getvalue() if hasattr(item, "getvalue") else bytes(item)
            if name == info["name"] and sha256_bytes(raw) == info["sha256"]:
                content = raw
                break
        if content is None:
            raise DatasetValidationError(f"Uploaded content for {role} could not be resolved.")
        payloads[role] = {"name": info["name"], "content": content, "sha256": info["sha256"]}
    return payloads


def _json_native(value):
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_native(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.bool_,)):
        return bool(value)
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


def _year_to_split(year: int) -> str:
    if year <= TRAIN_YEAR_MAX:
        return "train"
    if year <= VALIDATION_YEAR_MAX:
        return "validation"
    return "test"


def _safe_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def _iqr_outlier_summary(frame: pd.DataFrame, columns: list[str], label_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    label_map = label_map or {}
    rows = []
    combined = pd.Series(False, index=frame.index)
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.dropna()
        if len(valid) < 4 or valid.nunique() < 2:
            rows.append({
                "column": column,
                "label": label_map.get(column, column),
                "observed": int(len(valid)),
                "missing": int(values.isna().sum()),
                "q1": None,
                "q3": None,
                "lower_bound": None,
                "upper_bound": None,
                "outlier_count": 0,
                "outlier_pct": 0.0,
            })
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = ((values < lower) | (values > upper)).fillna(False)
        combined |= mask
        rows.append({
            "column": column,
            "label": label_map.get(column, column),
            "observed": int(len(valid)),
            "missing": int(values.isna().sum()),
            "q1": float(q1),
            "q3": float(q3),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "outlier_count": int(mask.sum()),
            "outlier_pct": float(mask.sum() / len(frame) * 100) if len(frame) else 0.0,
        })
    summary = {
        "outlier_cells": int(sum(row["outlier_count"] for row in rows)),
        "unique_rows_with_outliers": int(combined.sum()),
        "rows_with_outliers_pct": float(combined.mean() * 100) if len(frame) else 0.0,
        "treatment": "reported and retained; no rows removed or values capped (historical macroeconomic extremes represent genuine episodes)",
    }
    return pd.DataFrame(rows), summary


def _wide_to_long_indicator(frame: pd.DataFrame, indicator: str) -> pd.DataFrame:
    years = year_columns(frame)
    selected = frame[["Country Name", "Country Code"] + years].copy()
    selected["Country Name"] = selected["Country Name"].astype("string").str.strip()
    selected["Country Code"] = selected["Country Code"].astype("string").str.strip()
    selected = selected.dropna(subset=["Country Name", "Country Code"])
    selected = selected[(selected["Country Name"] != "") & (selected["Country Code"] != "")]
    long = selected.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=years,
        var_name="Year",
        value_name=indicator,
    )
    long["Year"] = pd.to_numeric(long["Year"], errors="coerce")
    long[indicator] = pd.to_numeric(long[indicator], errors="coerce")
    long = long.dropna(subset=["Year"])
    long["Year"] = long["Year"].astype(int)
    long = long.groupby(["Country Code", "Year"], as_index=False).agg(
        {"Country Name": "first", indicator: "first"}
    )
    return long


def _load_world_bank_metadata() -> dict:
    records: dict[str, dict] = {}
    for path in sorted(PROJECT_ROOT.glob("data/**/Metadata_Country*.csv")):
        try:
            meta = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        meta.columns = [str(column).strip() for column in meta.columns]
        if not {"Country Code", "Region", "IncomeGroup"}.issubset(meta.columns):
            continue
        for _, row in meta.iterrows():
            code = str(row["Country Code"]).strip() if pd.notna(row["Country Code"]) else ""
            if not code:
                continue
            region = None if pd.isna(row["Region"]) or str(row["Region"]).strip() == "" else str(row["Region"]).strip()
            income = None if pd.isna(row["IncomeGroup"]) or str(row["IncomeGroup"]).strip() == "" else str(row["IncomeGroup"]).strip()
            table_name = None if "TableName" not in meta.columns or pd.isna(row.get("TableName")) else str(row.get("TableName")).strip()
            records.setdefault(code, {"Region": region, "Income_Group": income, "TableName": table_name})
    return records


def _classify_entities(integrated: pd.DataFrame, metadata: dict, historical_regions: dict) -> pd.DataFrame:
    entities = integrated[["Country Code", "Country Name"]].copy()
    entities["Country Code"] = entities["Country Code"].astype(str).str.strip()
    entities["Country Name"] = entities["Country Name"].astype(str).str.strip()
    entities = entities.drop_duplicates(subset=["Country Code"], keep="first").sort_values("Country Code")
    rows = []
    for _, row in entities.iterrows():
        code = row["Country Code"]
        info = metadata.get(code)
        if info is None and code in historical_regions:
            info = {
                "Region": historical_regions[code].get("region"),
                "Income_Group": historical_regions[code].get("income_group"),
            }
        if info is None:
            rows.append({
                "Country_Code": code,
                "Country_Name": row["Country Name"],
                "Region": None,
                "Income_Group": None,
                "Entity_Type": "Unknown",
            })
            continue
        region = info.get("Region")
        income = info.get("Income_Group")
        entity_type = "Country" if region and income else ("Aggregate" if not region and not income else "Unknown")
        rows.append({
            "Country_Code": code,
            "Country_Name": row["Country Name"],
            "Region": region,
            "Income_Group": income,
            "Entity_Type": entity_type,
        })
    return pd.DataFrame(rows)


def _compute_classification_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cr_dict = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    cr_text = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
        digits=4, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "zero_negative_growth": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "positive_growth": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "order": "rows=true [Zero/Negative Growth, Positive Growth], cols=pred [Zero/Negative Growth, Positive Growth]",
            "matrix": cm.tolist(),
            "true_zero_negative_pred_zero_negative": int(cm[0][0]),
            "true_zero_negative_pred_positive": int(cm[0][1]),
            "true_positive_pred_zero_negative": int(cm[1][0]),
            "true_positive_pred_positive": int(cm[1][1]),
        },
        "classification_report_dict": cr_dict,
        "classification_report_text": cr_text,
    }


def _make_classification_stage(cleaned: pd.DataFrame) -> dict:
    import joblib

    config_path = CLASSIFICATION_DIR / "model_config.json"
    pipeline_path = CLASSIFICATION_DIR / "preprocessing_pipeline_reference.joblib"
    dt_path = CLASSIFICATION_DIR / "decision_tree_best.joblib"
    rf_path = CLASSIFICATION_DIR / "random_forest_best.joblib"
    for path in [config_path, pipeline_path, dt_path, rf_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required saved classification artifact is missing: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_features = config.get("raw_feature_columns") or config.get("feature_names", [])[:8]
    if list(expected_features) != list(RAW_FEATURES):
        raise ValueError(
            "Saved model feature schema does not match the eight documented lagged predictors."
        )
    feature_names = config.get("feature_names", [])
    if len(feature_names) != 16:
        raise ValueError("Saved model configuration does not list the expected 16 processed features.")

    pipeline = joblib.load(pipeline_path)
    decision_tree = joblib.load(dt_path)
    random_forest = joblib.load(rf_path)

    model_inputs = {}
    for split in ["train", "validation", "test"]:
        split_frame = cleaned.loc[cleaned["split"] == split].sort_values(["country_code", "year"]).reset_index(drop=True)
        if split_frame.empty:
            raise ValueError(f"Uploaded historical dataset produced no rows for the {split} split.")
        raw_features = split_frame[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            transformed = pipeline.transform(raw_features)
        transformed = np.asarray(transformed)
        if transformed.ndim != 2 or transformed.shape[1] != len(feature_names):
            raise ValueError(
                f"Saved preprocessing pipeline produced {transformed.shape} output; expected 16 features."
            )
        if not np.isfinite(transformed).all():
            raise ValueError("Saved preprocessing pipeline produced non-finite values.")
        transformed_frame = pd.DataFrame(transformed, columns=feature_names, index=split_frame.index)
        model_inputs[split] = {
            "frame": split_frame,
            "raw_features": raw_features,
            "transformed": transformed_frame,
            "y": split_frame["target"].astype(int).to_numpy(),
        }

    majority_class = int(pd.Series(model_inputs["train"]["y"]).mode().iloc[0])
    majority_label = CLASS_LABELS[majority_class]

    results_by_model = {"baseline_majority": {}, "decision_tree": {}, "random_forest": {}}
    prediction_frames = {}
    metric_rows = []

    for split in ["train", "validation", "test"]:
        block = model_inputs[split]
        y = block["y"]
        baseline_pred = np.full(shape=len(y), fill_value=majority_class, dtype=int)
        dt_pred = decision_tree.predict(block["transformed"]).astype(int)
        rf_pred = random_forest.predict(block["transformed"]).astype(int)
        dt_prob = decision_tree.predict_proba(block["transformed"])[:, 1]
        rf_prob = random_forest.predict_proba(block["transformed"])[:, 1]

        predictions = {
            "baseline_majority": baseline_pred,
            "decision_tree": dt_pred,
            "random_forest": rf_pred,
        }
        for model_name, predictions_array in predictions.items():
            metrics = _compute_classification_metrics(y, predictions_array)
            results_by_model[model_name][split] = metrics
            metric_rows.append({
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                "split": split,
                "split_label": SPLIT_LABELS[split],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "zero_negative_precision": metrics["zero_negative_growth"]["precision"],
                "zero_negative_recall": metrics["zero_negative_growth"]["recall"],
                "zero_negative_f1": metrics["zero_negative_growth"]["f1"],
                "positive_precision": metrics["positive_growth"]["precision"],
                "positive_recall": metrics["positive_growth"]["recall"],
                "positive_f1": metrics["positive_growth"]["f1"],
            })

        pred_frame = block["frame"][["country_code", "country_name", "region", "income_group", "year", "gdp_growth_pct", "target", "split"]].copy()
        pred_frame["actual_label"] = [CLASS_LABELS[int(value)] for value in y]
        pred_frame["baseline_prediction"] = [CLASS_LABELS[int(value)] for value in baseline_pred]
        pred_frame["decision_tree_prediction"] = [CLASS_LABELS[int(value)] for value in dt_pred]
        pred_frame["decision_tree_positive_probability"] = dt_prob
        pred_frame["random_forest_prediction"] = [CLASS_LABELS[int(value)] for value in rf_pred]
        pred_frame["random_forest_positive_probability"] = rf_prob
        prediction_frames[split] = pred_frame

    selected_model = config.get("selected_model_based_on_validation", "decision_tree")
    if selected_model not in ["decision_tree", "random_forest"]:
        selected_model = "decision_tree"

    output_feature_names = list(pipeline.named_steps["imputer"].get_feature_names_out())
    if len(output_feature_names) != 16:
        output_feature_names = list(feature_names)

    importance_frames = {}
    for model_name, model in [("decision_tree", decision_tree), ("random_forest", random_forest)]:
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            continue
        rows = []
        for feature, raw_importance in zip(output_feature_names, importances):
            is_missing = str(feature).startswith("missingindicator_")
            base = str(feature)[len("missingindicator_"):] if is_missing else str(feature)
            explanation = (
                "Missing-value indicator from the saved training-only imputer; reflects data-availability patterns."
                if is_missing
                else next((item[2] for item in FEATURE_DEFINITIONS if item[0] == base), "")
            )
            rows.append({
                "feature": str(feature),
                "base_feature": base,
                "feature_kind": "missingness_indicator" if is_missing else "economic_feature",
                "importance": float(raw_importance),
                "explanation": explanation,
            })
        importance_frame = pd.DataFrame(rows).sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)
        importance_frame.insert(0, "rank", np.arange(1, len(importance_frame) + 1))
        importance_frames[model_name] = importance_frame

    metrics_frame = pd.DataFrame(metric_rows)
    info = {
        "selected_model": selected_model,
        "selected_model_label": MODEL_LABELS[selected_model],
        "class_labels": {str(key): value for key, value in CLASS_LABELS.items()},
        "majority_baseline": {
            "majority_class": majority_class,
            "majority_class_label": majority_label,
            "source": "majority class of the current uploaded training split",
        },
        "split_sizes": {split: int(len(model_inputs[split]["frame"])) for split in ["train", "validation", "test"]},
        "feature_names": feature_names,
        "raw_feature_columns": RAW_FEATURES,
        "feature_schema_verified": True,
        "pipeline_output_features": 16,
        "model_retrained": False,
        "saved_model_reuse_only": True,
        "saved_artifact_hashes": {
            "preprocessing_pipeline": sha256_bytes(pipeline_path.read_bytes()),
            "decision_tree": sha256_bytes(dt_path.read_bytes()),
            "random_forest": sha256_bytes(rf_path.read_bytes()),
            "model_config": sha256_bytes(config_path.read_bytes()),
        },
        "reference_config_selected_model": selected_model,
        "models_evaluated": ["baseline_majority", "decision_tree", "random_forest"],
        "feature_importance_notes": "Importances are read directly from the saved fitted tree/forest models; no model was refit.",
    }
    return {
        "metrics": results_by_model,
        "metrics_frame": metrics_frame,
        "predictions": prediction_frames,
        "feature_importance": importance_frames,
        "info": info,
        "config": config,
    }


def _growth_categories(series: pd.Series, low_positive_max: float) -> pd.Series:
    result = pd.Series(index=series.index, dtype="object")
    result.loc[series <= 0] = "Negative/Zero"
    result.loc[(series > 0) & (series <= low_positive_max)] = "Low Positive"
    result.loc[series > low_positive_max] = "High Positive"
    return result


def _tertile_categories(series: pd.Series, low_max: float, medium_max: float) -> pd.Series:
    result = pd.Series(index=series.index, dtype="object")
    result.loc[series <= low_max] = "Low"
    result.loc[(series > low_max) & (series <= medium_max)] = "Medium"
    result.loc[series > medium_max] = "High"
    return result


def _make_association_stage(cleaned: pd.DataFrame) -> dict:
    import mlxtend
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    raw = cleaned.sort_values(["country_code", "year"]).reset_index(drop=True)
    raw_country_codes = set(raw["country_code"].astype(str))
    duplicate_country_year_raw = int(raw.duplicated(["country_code", "year"]).sum())
    if duplicate_country_year_raw:
        raise ValueError("Duplicate country-year rows prevent association-rule preparation.")

    missing_rows = []
    for label, column in [("Outcome: GDP_Growth_Outcome", OUTCOME_COLUMN)] + [
        (spec["name"], spec["column"]) for spec in ASSOCIATION_INDICATORS
    ]:
        series = raw[column]
        missing_count = int(series.isna().sum())
        observed = series.dropna()
        missing_rows.append({
            "indicator": label,
            "column": column,
            "raw_rows": int(len(raw)),
            "missing_count": missing_count,
            "missing_pct": float(missing_count / len(raw) * 100) if len(raw) else 0.0,
            "observed_count": int(observed.shape[0]),
            "observed_min": float(observed.min()) if len(observed) else None,
            "observed_median": float(observed.median()) if len(observed) else None,
            "observed_max": float(observed.max()) if len(observed) else None,
        })
    missingness_audit = pd.DataFrame(missing_rows)

    complete_mask = raw[ASSOCIATION_COLUMNS + [OUTCOME_COLUMN]].notna().all(axis=1)
    complete = raw.loc[complete_mask].sort_values(["country_code", "year"]).reset_index(drop=True)
    excluded_count = int((~complete_mask).sum())
    duplicate_country_year_complete = int(complete.duplicated(["country_code", "year"]).sum())
    if complete.empty:
        raise ValueError("No complete-case rows remain after missing-value filtering.")
    if duplicate_country_year_complete:
        raise ValueError("Duplicate country-year rows remain in the complete-case association sample.")

    outcome_positive = complete.loc[complete[OUTCOME_COLUMN] > 0, OUTCOME_COLUMN]
    if outcome_positive.empty:
        raise ValueError("No positive GDP growth observations are available for outcome discretization.")
    outcome_low_positive_max = float(outcome_positive.median())
    lagged_positive = complete.loc[complete["growth_lag1_pct"] > 0, "growth_lag1_pct"]
    if lagged_positive.empty:
        raise ValueError("No positive prior-year GDP growth observations are available for discretization.")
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
    for spec in ASSOCIATION_INDICATORS:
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
                "degenerate_thresholds": bool(not (lower < upper)),
                "values_equal_to_low_threshold": int((series == lower).sum()),
                "values_equal_to_medium_threshold": int((series == upper).sum()),
                "categories": spec["categories"],
            }

    category_frame = pd.DataFrame(index=complete.index)
    category_frame[OUTCOME_NAME] = _growth_categories(
        complete[OUTCOME_COLUMN], thresholds[OUTCOME_NAME]["low_positive_max"]
    )
    for spec in ASSOCIATION_INDICATORS:
        name = spec["name"]
        column = spec["column"]
        if spec["kind"] == "growth":
            category_frame[name] = _growth_categories(complete[column], thresholds[name]["low_positive_max"])
        else:
            category_frame[name] = _tertile_categories(
                complete[column],
                thresholds[name]["low_max_inclusive"],
                thresholds[name]["medium_max_inclusive"],
            )
        counts = category_frame[name].value_counts()
        threshold_counts = {label: int(counts.get(label, 0)) for label in spec["categories"]}
        thresholds[name]["category_counts"] = threshold_counts
        thresholds[name]["category_pct"] = {
            label: float(value / len(complete) * 100) for label, value in threshold_counts.items()
        }
        if any(value == 0 for value in threshold_counts.values()):
            raise ValueError(
                f"Empty discretization category for {name}: {threshold_counts}. "
                "Association-rule mining cannot proceed; the execution failed without producing partial results."
            )
    outcome_counts = category_frame[OUTCOME_NAME].value_counts()
    outcome_count_map = {label: int(outcome_counts.get(label, 0)) for label in OUTCOME_LABELS}
    thresholds[OUTCOME_NAME]["category_counts"] = outcome_count_map
    thresholds[OUTCOME_NAME]["category_pct"] = {
        label: float(value / len(complete) * 100) for label, value in outcome_count_map.items()
    }
    if any(value == 0 for value in outcome_count_map.values()):
        raise ValueError(f"Empty GDP growth outcome category: {outcome_count_map}.")

    item_order = [f"{OUTCOME_NAME}={label}" for label in OUTCOME_LABELS]
    for spec in ASSOCIATION_INDICATORS:
        item_order.extend(f"{spec['name']}={label}" for label in spec["categories"])

    transactions = complete[
        ["country_code", "country_name", "region", "income_group", "year", "split", OUTCOME_COLUMN] + ASSOCIATION_COLUMNS
    ].copy()
    transactions = pd.concat([transactions, category_frame], axis=1)
    transaction_item_lists = []
    transaction_text = []
    for _, row in transactions.iterrows():
        items = [f"{OUTCOME_NAME}={row[OUTCOME_NAME]}"]
        for spec in ASSOCIATION_INDICATORS:
            items.append(f"{spec['name']}={row[spec['name']]}")
        transaction_item_lists.append(items)
        transaction_text.append(" & ".join(items))
    transactions.insert(0, "transaction_id", np.arange(1, len(transactions) + 1))
    transactions["transaction_items"] = transaction_text

    encoder = TransactionEncoder()
    one_hot_array = encoder.fit_transform(transaction_item_lists)
    one_hot = pd.DataFrame(one_hot_array, columns=encoder.columns_, dtype=bool)
    one_hot.index = transactions["transaction_id"].to_numpy()
    one_hot.index.name = "transaction_id"
    one_hot = one_hot.reindex(columns=item_order, fill_value=False)
    if list(one_hot.columns) != item_order:
        raise ValueError("One-hot transaction columns do not match the documented item schema.")
    expected_items_per_row = 1 + len(ASSOCIATION_INDICATORS)
    if not bool((one_hot.sum(axis=1) == expected_items_per_row).all()):
        raise ValueError("Every transaction must contain one outcome item and one item per indicator.")
    if bool(one_hot.isna().any().any()):
        raise ValueError("One-hot transaction matrix contains missing values.")

    n = len(one_hot)

    def make_frequent_itemsets(one_hot_frame: pd.DataFrame):
        frequent = apriori(
            one_hot_frame,
            min_support=MIN_SUPPORT,
            use_colnames=True,
            max_len=None,
            verbose=0,
            low_memory=False,
            n_jobs=1,
        )
        if frequent.empty:
            raise ValueError("Apriori returned no frequent itemsets at the configured support threshold.")
        records = []
        for _, row in frequent.iterrows():
            items = tuple(sorted(str(item) for item in row["itemsets"]))
            records.append({
                "itemsets": " & ".join(items),
                "itemset_length": int(len(items)),
                "support": float(row["support"]),
                "n_observations": int(round(float(row["support"]) * n)),
            })
        frame = pd.DataFrame(records).sort_values(
            ["support", "itemset_length", "itemsets"], ascending=[False, True, True]
        ).reset_index(drop=True)
        return frame, frequent

    frequent_frame, frequent_raw = make_frequent_itemsets(one_hot)

    def make_all_rules(frequent_input, min_confidence: float = MIN_CONFIDENCE):
        raw_rules = association_rules(
            frequent_input, metric="confidence", min_threshold=min_confidence, support_only=False
        )
        output_columns = [
            "antecedents", "consequents", "antecedent_support", "consequent_support",
            "support", "confidence", "lift", "leverage", "conviction",
            "n_observations", "antecedent_length", "consequent_length",
        ]
        if raw_rules.empty:
            return pd.DataFrame(columns=output_columns + ["antecedent_items", "consequent_items"])
        records = []
        for _, row in raw_rules.iterrows():
            antecedents = tuple(sorted(str(item) for item in row["antecedents"]))
            consequents = tuple(sorted(str(item) for item in row["consequents"]))
            records.append({
                "antecedents": " & ".join(antecedents),
                "consequents": " & ".join(consequents),
                "antecedent_support": float(row["antecedent support"]),
                "consequent_support": float(row["consequent support"]),
                "support": float(row["support"]),
                "confidence": float(row["confidence"]),
                "lift": float(row["lift"]),
                "leverage": float(row["leverage"]),
                "conviction": float(row["conviction"]),
                "n_observations": int(round(float(row["support"]) * n)),
                "antecedent_length": int(len(antecedents)),
                "consequent_length": int(len(consequents)),
                "antecedent_items": frozenset(antecedents),
                "consequent_items": frozenset(consequents),
            })
        frame = pd.DataFrame(records).sort_values(
            ["support", "confidence", "lift", "antecedents", "consequents"],
            ascending=[False, False, False, True, True],
        ).reset_index(drop=True)
        frame.insert(0, "rule_id", np.arange(1, len(frame) + 1))
        return frame

    all_rules = make_all_rules(frequent_raw, MIN_CONFIDENCE)

    def outcome_consequent_mask(rules_frame: pd.DataFrame) -> pd.Series:
        if rules_frame.empty:
            return pd.Series(dtype=bool)
        def is_single_outcome(items) -> bool:
            return len(items) == 1 and next(iter(items)) in OUTCOME_ITEMS
        def has_outcome_antecedent(items) -> bool:
            return any(str(item).startswith(f"{OUTCOME_NAME}=") for item in items)
        mask = rules_frame["consequent_items"].apply(is_single_outcome)
        mask &= ~rules_frame["antecedent_items"].apply(has_outcome_antecedent)
        return mask

    mask = outcome_consequent_mask(all_rules)
    if len(mask) == len(all_rules):
        mask = mask & (all_rules["lift"] >= MIN_LIFT)
    filtered = all_rules.loc[mask].copy()
    if not filtered.empty:
        filtered["outcome"] = filtered["consequent_items"].apply(lambda items: next(iter(items)))
        filtered = filtered.sort_values(
            ["lift", "confidence", "support", "antecedent_length", "antecedents", "consequents"],
            ascending=[False, False, False, True, True, True],
        ).reset_index(drop=True)
        # Verify metrics directly against the one-hot transaction matrix.
        max_error = {"support": 0.0, "confidence": 0.0, "lift": 0.0}
        n_obs_diffs = 0
        for idx, row in filtered.iterrows():
            ant = list(row["antecedent_items"])
            con = list(row["consequent_items"])
            mask_a = one_hot[ant].all(axis=1).to_numpy(dtype=bool)
            mask_c = one_hot[con].all(axis=1).to_numpy(dtype=bool)
            mask_ac = mask_a & mask_c
            n_a = int(mask_a.sum())
            n_c = int(mask_c.sum())
            n_ac = int(mask_ac.sum())
            if n_a == 0 or n_c == 0:
                raise ValueError("Association rule has zero antecedent or consequent support.")
            support_calc = n_ac / n
            confidence_calc = n_ac / n_a
            lift_calc = confidence_calc / (n_c / n)
            max_error["support"] = max(max_error["support"], abs(support_calc - float(row["support"])))
            max_error["confidence"] = max(max_error["confidence"], abs(confidence_calc - float(row["confidence"])))
            max_error["lift"] = max(max_error["lift"], abs(lift_calc - float(row["lift"])))
            if n_ac != int(row["n_observations"]):
                n_obs_diffs += 1
            filtered.at[idx, "n_observations"] = n_ac
        if len(filtered) == 0:
            raise ValueError("No association rules remain after filtering; execution failed.")
        filtered.insert(0, "rank_overall", np.arange(1, len(filtered) + 1))
        filtered["rank_within_outcome"] = filtered.groupby("outcome").cumcount() + 1
        metric_errors = {
            "max_abs_error": float(max(max_error.values())),
            "support": float(max_error["support"]),
            "confidence": float(max_error["confidence"]),
            "lift": float(max_error["lift"]),
            "n_observation_differences": int(n_obs_diffs),
        }
    else:
        metric_errors = {"max_abs_error": 0.0, "support": 0.0, "confidence": 0.0, "lift": 0.0, "n_observation_differences": 0}

    if filtered.empty:
        raise ValueError("No association rules remain after filtering; check thresholds. Execution failed.")

    filtered_output_columns = [
        "rank_overall", "rank_within_outcome", "outcome", "antecedents", "consequents",
        "antecedent_support", "consequent_support", "support", "confidence", "lift",
        "leverage", "conviction", "n_observations", "antecedent_length", "consequent_length",
    ]
    filtered_out = filtered[filtered_output_columns].copy()
    top_rules = filtered.loc[filtered["rank_within_outcome"] <= 10, filtered_output_columns].copy()

    def top_share(series: pd.Series):
        counts = series.value_counts()
        top_value = counts.index[0]
        return top_value, int(counts.iloc[0]), float(counts.iloc[0] / len(series))

    dominance_records = []
    meta = transactions.set_index("transaction_id").loc[one_hot.index]
    for _, row in filtered.iterrows():
        ant = list(row["antecedent_items"])
        con = list(row["consequent_items"])
        match_mask = one_hot[ant].all(axis=1).to_numpy(dtype=bool) & one_hot[con].all(axis=1).to_numpy(dtype=bool)
        matched = meta.loc[one_hot.index[match_mask]]
        top_country, top_country_count, top_country_share = top_share(matched["country_code"])
        top_year, top_year_count, top_year_share = top_share(matched["year"])
        decades = matched["year"].apply(lambda year: int(year // 10 * 10))
        top_decade, top_decade_count, top_decade_share = top_share(decades)
        top_country_name = matched.loc[matched["country_code"] == top_country, "country_name"].iloc[0]
        dominance_records.append({
            "rank_overall": int(row["rank_overall"]),
            "rank_within_outcome": int(row["rank_within_outcome"]),
            "outcome": row["outcome"],
            "antecedents": row["antecedents"],
            "consequents": row["consequents"],
            "support": float(row["support"]),
            "confidence": float(row["confidence"]),
            "lift": float(row["lift"]),
            "n_observations": int(len(matched)),
            "n_countries": int(matched["country_code"].nunique()),
            "year_min": int(matched["year"].min()),
            "year_max": int(matched["year"].max()),
            "top_country": str(top_country),
            "top_country_name": str(top_country_name),
            "top_country_count": int(top_country_count),
            "top_country_share": float(top_country_share),
            "top_year": int(top_year),
            "top_year_share": float(top_year_share),
            "top_decade": int(top_decade),
            "top_decade_share": float(top_decade_share),
        })
    dominance = pd.DataFrame(dominance_records)

    def threshold_sensitivity() -> pd.DataFrame:
        rows = []
        for support in [0.015, 0.02, 0.03, 0.05]:
            frequent = apriori(
                one_hot, min_support=support, use_colnames=True, max_len=None,
                verbose=0, low_memory=False, n_jobs=1,
            )
            if frequent.empty:
                rows.append({
                    "parameter_tested": "min_support", "min_support": support,
                    "min_confidence": MIN_CONFIDENCE, "min_lift": MIN_LIFT,
                    "frequent_itemsets": 0, "rules_generated": 0,
                    "outcome_consequent_rules": 0, "final_rules": 0,
                    "negative_zero_rules": 0, "low_positive_rules": 0, "high_positive_rules": 0,
                })
                continue
            rules = association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)
            if rules.empty:
                outcome = rules
                final = rules
            else:
                outcome = rules[rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)]
                final = rules[
                    rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
                    & ~rules["antecedents"].apply(lambda s: any(str(item).startswith(f"{OUTCOME_NAME}=") for item in s))
                    & (rules["lift"] >= MIN_LIFT)
                ]
            counts = (
                {item: 0 for item in OUTCOME_ITEMS}
                if len(final) == 0
                else {item: int((final["consequents"].apply(lambda s: next(iter(s))) == item).sum()) for item in OUTCOME_ITEMS}
            )
            rows.append({
                "parameter_tested": "min_support", "min_support": support,
                "min_confidence": MIN_CONFIDENCE, "min_lift": MIN_LIFT,
                "frequent_itemsets": int(len(frequent)),
                "rules_generated": int(len(rules)),
                "outcome_consequent_rules": int(len(outcome)),
                "final_rules": int(len(final)),
                "negative_zero_rules": counts[OUTCOME_ITEMS[0]],
                "low_positive_rules": counts[OUTCOME_ITEMS[1]],
                "high_positive_rules": counts[OUTCOME_ITEMS[2]],
            })
        frequent = apriori(
            one_hot, min_support=MIN_SUPPORT, use_colnames=True, max_len=None,
            verbose=0, low_memory=False, n_jobs=1,
        )
        for confidence in [0.30, 0.40, 0.50]:
            rules = association_rules(frequent, metric="confidence", min_threshold=confidence)
            if rules.empty:
                outcome = rules
                final = rules
            else:
                outcome = rules[rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)]
                final = rules[
                    rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
                    & ~rules["antecedents"].apply(lambda s: any(str(item).startswith(f"{OUTCOME_NAME}=") for item in s))
                    & (rules["lift"] >= MIN_LIFT)
                ]
            counts = (
                {item: 0 for item in OUTCOME_ITEMS}
                if len(final) == 0
                else {item: int((final["consequents"].apply(lambda s: next(iter(s))) == item).sum()) for item in OUTCOME_ITEMS}
            )
            rows.append({
                "parameter_tested": "min_confidence", "min_support": MIN_SUPPORT,
                "min_confidence": confidence, "min_lift": MIN_LIFT,
                "frequent_itemsets": int(len(frequent)),
                "rules_generated": int(len(rules)),
                "outcome_consequent_rules": int(len(outcome)),
                "final_rules": int(len(final)),
                "negative_zero_rules": counts[OUTCOME_ITEMS[0]],
                "low_positive_rules": counts[OUTCOME_ITEMS[1]],
                "high_positive_rules": counts[OUTCOME_ITEMS[2]],
            })
        return pd.DataFrame(rows)

    sensitivity = threshold_sensitivity()

    by_outcome = {}
    for outcome in OUTCOME_ITEMS:
        subset = filtered.loc[filtered["outcome"] == outcome]
        by_outcome[outcome] = {
            "count": int(len(subset)),
            "max_support": float(subset["support"].max()) if len(subset) else None,
            "max_confidence": float(subset["confidence"].max()) if len(subset) else None,
            "max_lift": float(subset["lift"].max()) if len(subset) else None,
            "min_support": float(subset["support"].min()) if len(subset) else None,
            "min_confidence": float(subset["confidence"].min()) if len(subset) else None,
            "min_lift": float(subset["lift"].min()) if len(subset) else None,
        }

    dominance_summary = {
        "rules_analyzed": int(len(dominance)),
        "max_top_country_share": float(dominance["top_country_share"].max()),
        "max_top_country_share_rule": (
            str(dominance.loc[dominance["top_country_share"].idxmax(), "antecedents"])
            + " -> "
            + str(dominance.loc[dominance["top_country_share"].idxmax(), "consequents"])
        ),
        "max_top_decade_share": float(dominance["top_decade_share"].max()),
        "max_top_decade_share_rule": (
            str(dominance.loc[dominance["top_decade_share"].idxmax(), "antecedents"])
            + " -> "
            + str(dominance.loc[dominance["top_decade_share"].idxmax(), "consequents"])
        ),
        "max_top_year_share": float(dominance["top_year_share"].max()),
        "max_top_year_share_rule": (
            str(dominance.loc[dominance["top_year_share"].idxmax(), "antecedents"])
            + " -> "
            + str(dominance.loc[dominance["top_year_share"].idxmax(), "consequents"])
        ),
        "rules_with_top_country_share_over_20pct": int((dominance["top_country_share"] > 0.20).sum()),
        "rules_with_top_decade_share_over_50pct": int((dominance["top_decade_share"] > 0.50).sum()),
        "outcome_summary": {
            outcome: {
                "rules": int((dominance["outcome"] == outcome).sum()),
                "max_top_country_share": float(dominance.loc[dominance["outcome"] == outcome, "top_country_share"].max()) if (dominance["outcome"] == outcome).any() else None,
                "max_top_decade_share": float(dominance.loc[dominance["outcome"] == outcome, "top_decade_share"].max()) if (dominance["outcome"] == outcome).any() else None,
                "median_n_countries": float(dominance.loc[dominance["outcome"] == outcome, "n_countries"].median()) if (dominance["outcome"] == outcome).any() else None,
            }
            for outcome in OUTCOME_ITEMS
        },
    }

    analysis_rows = int(len(complete))
    country_count = int(complete["country_code"].nunique())
    raw_country_count = int(raw["country_code"].nunique())
    year_min = int(complete["year"].min())
    year_max = int(complete["year"].max())
    raw_year_min = int(raw["year"].min())
    raw_year_max = int(raw["year"].max())
    outcome_counts_named = {label: int(outcome_count_map[label]) for label in OUTCOME_LABELS}
    by_length = {str(k): int(v) for k, v in frequent_frame["itemset_length"].value_counts().sort_index().items()}

    top_rules_by_outcome = []
    for outcome in OUTCOME_ITEMS:
        subset = filtered.loc[filtered["outcome"] == outcome].head(5)
        for _, row in subset.iterrows():
            top_rules_by_outcome.append({
                "outcome": outcome,
                "rank_within_outcome": int(row["rank_within_outcome"]),
                "antecedents": row["antecedents"],
                "consequents": row["consequents"],
                "support": float(row["support"]),
                "confidence": float(row["confidence"]),
                "lift": float(row["lift"]),
                "n_observations": int(row["n_observations"]),
            })

    min_obs_negative = by_outcome[OUTCOME_ITEMS[0]]["count"]
    limitations = [
        (
            f"Complete-case deletion retains {analysis_rows:,} of {len(raw):,} raw rows "
            f"({analysis_rows / len(raw) * 100:.2f}%), covering {country_count} of {raw_country_count} countries "
            f"and {year_min}–{year_max}; missingness is not random and excludes earlier years and "
            "countries with incomplete reporting."
        ),
        (
            "Rules describe lagged associations in the complete-case sample, not causal effects or "
            "out-of-sample predictive performance."
        ),
        (
            f"Minimum support {MIN_SUPPORT * 100:.1f}% yields at least "
            f"{int(math.ceil(MIN_SUPPORT * analysis_rows))} observations per rule; rare contraction rules "
            f"are sensitive to modest data changes ({min_obs_negative} Negative/Zero consequent rule(s) in this execution)."
        ),
        (
            "Quantile cutoffs are estimated from the uploaded complete-case sample and collapse "
            "within-category magnitude, including extreme macroeconomic values in the top categories."
        ),
        (
            "Apriori produces many nested/overlapping rules; the ranked table should be read with "
            "that overlap and with support/dominance diagnostics in mind."
        ),
        (
            "Missing values were excluded rather than encoded as economic levels; complete-case selection "
            "can bias results toward better-reporting economies and later decades."
        ),
        (
            "Historical World Bank values include revisions and provisional latest-year observations; "
            "the analysis is descriptive and not causal."
        ),
    ]

    report = {
        "generated_at_utc": utc_now_iso(),
        "dataset": {
            "source": "uploaded historical dataset",
            "raw_rows": int(len(raw)),
            "raw_countries": raw_country_count,
            "raw_year_min": raw_year_min,
            "raw_year_max": raw_year_max,
            "analysis_rows": analysis_rows,
            "excluded_rows": excluded_count,
            "excluded_pct": float(excluded_count / len(raw) * 100) if len(raw) else 0.0,
            "analysis_countries": country_count,
            "year_min": year_min,
            "year_max": year_max,
            "outcome_counts": outcome_counts_named,
            "missing_strategy": "complete-case deletion across the five selected lagged indicators and the non-missing current-year GDP growth outcome",
            "all_entities_individual_countries": bool(clean_all_countries(cleaned)),
        },
        "apriori_configuration": {
            "library": {"mlxtend": mlxtend.__version__},
            "min_support": MIN_SUPPORT,
            "min_confidence": MIN_CONFIDENCE,
            "min_lift": MIN_LIFT,
            "min_support_observations": int(math.ceil(MIN_SUPPORT * analysis_rows)),
            "max_len": None,
            "random_seed": SEED,
        },
        "counts": {
            "frequent_itemsets": int(len(frequent_frame)),
            "frequent_itemsets_by_length": by_length,
            "generated_rules": int(len(all_rules)),
            "outcome_consequent_rules": int(outcome_consequent_mask(all_rules).sum()) if len(all_rules) else 0,
            "filtered_ranked_rules": int(len(filtered)),
            "by_outcome": by_outcome,
        },
        "top_rules_by_outcome": top_rules_by_outcome,
        "dominance_summary": dominance_summary,
        "threshold_sensitivity": sensitivity.to_dict(orient="records"),
        "verification": {
            "one_hot_rows": int(one_hot.shape[0]),
            "one_hot_columns": int(one_hot.shape[1]),
            "one_hot_missing_cells": int(one_hot.isna().sum().sum()),
            "one_hot_row_sum_equals_expected": bool((one_hot.sum(axis=1) == expected_items_per_row).all()),
            "one_hot_each_row_has_one_outcome": bool((one_hot[OUTCOME_ITEMS].sum(axis=1) == 1).all()),
            "all_entities_are_individual_countries": bool(clean_all_countries(cleaned)),
            "missing_values_in_transaction_inputs": int(complete[ASSOCIATION_COLUMNS + [OUTCOME_COLUMN]].isna().sum().sum()),
            "duplicate_country_year_rows": duplicate_country_year_complete,
            "no_outcome_item_in_antecedents": True,
            "all_consequents_are_single_outcome": True,
            "all_filtered_rules_meet_thresholds": bool(
                (filtered["support"] >= MIN_SUPPORT - 1e-12).all()
                and (filtered["confidence"] >= MIN_CONFIDENCE - 1e-12).all()
                and (filtered["lift"] >= MIN_LIFT - 1e-12).all()
            ),
            "filtered_metrics_max_abs_error": float(metric_errors["max_abs_error"]),
            "n_observations_exact_match": bool(metric_errors["n_observation_differences"] == 0),
            "random_seed": SEED,
            "executed_on_uploaded_data": True,
            "saved_reference_rules_loaded": False,
        },
        "limitations": limitations,
    }

    discretization = {
        "prepared_at_utc": utc_now_iso(),
        "random_seed": SEED,
        "source_dataset": {
            "path": "uploaded historical dataset",
            "description": "Prepared raw country-year economic dataset (actual lagged values; not scaled or imputed)",
            "raw_rows": int(len(raw)),
            "raw_countries": raw_country_count,
            "raw_year_min": raw_year_min,
            "raw_year_max": raw_year_max,
            "raw_duplicate_country_year_rows": duplicate_country_year_raw,
        },
        "missing_value_handling": {
            "strategy": "complete-case deletion across the five selected lagged indicators and the non-missing current-year GDP growth outcome",
            "imputation_applied": False,
            "missing_encoded_as_economic_category": False,
            "analysis_rows": analysis_rows,
            "excluded_rows": excluded_count,
            "excluded_pct": float(excluded_count / len(raw) * 100) if len(raw) else 0.0,
        },
        "analysis_population": {
            "rows": analysis_rows,
            "countries": country_count,
            "year_min": year_min,
            "year_max": year_max,
            "duplicate_country_year_rows": duplicate_country_year_complete,
            "outcome_counts": outcome_counts_named,
        },
        "discretization": {
            "thresholds": thresholds,
            "item_schema": {
                "items_per_transaction": expected_items_per_row,
                "total_items": len(item_order),
                "item_order": item_order,
            },
        },
    }

    return {
        "filtered_rules": filtered_out,
        "all_rules": all_rules.drop(columns=["antecedent_items", "consequent_items"], errors="ignore"),
        "frequent_itemsets": frequent_frame,
        "top_rules": top_rules,
        "dominance": dominance,
        "sensitivity": sensitivity,
        "missingness": missingness_audit,
        "transactions": transactions,
        "one_hot": one_hot,
        "report": report,
        "discretization": discretization,
        "thresholds": thresholds,
        "item_order": item_order,
        "config": {
            "random_seed": SEED,
            "library": {"mlxtend": mlxtend.__version__},
            "algorithm": "apriori",
            "min_support": MIN_SUPPORT,
            "min_confidence": MIN_CONFIDENCE,
            "min_lift": MIN_LIFT,
            "min_support_observations": int(math.ceil(MIN_SUPPORT * analysis_rows)),
            "executed_on_uploaded_data": True,
            "saved_reference_rules_loaded": False,
        },
    }


def clean_all_countries(cleaned: pd.DataFrame) -> bool:
    return bool(
        cleaned["region"].notna().all()
        and cleaned["income_group"].notna().all()
        and cleaned["country_code"].astype(str).str.fullmatch(r"[A-Z]{3}").all()
    )


def _preprocess_historical(raw: pd.DataFrame) -> dict:
    working = normalize_columns(raw)
    required = [column for column in HISTORICAL_COLUMNS if column in working.columns]
    # raw is already schema-validated; coerce again defensively.
    working = _safe_numeric(working, NUMERIC_HISTORICAL_COLUMNS)
    for column in ["country_code", "country_name", "region", "income_group", "target_label", "split"]:
        working[column] = working[column].astype("string").str.strip()

    initial_rows = int(len(working))
    unusable_masks = {}
    reason_counts = {}

    def add_reason(mask: pd.Series, name: str):
        unusable_masks[name] = mask
        reason_counts[name] = int(mask.sum())

    code = working["country_code"].fillna("")
    add_reason(~code.str.fullmatch(r"[A-Z]{3}"), "invalid_country_code")
    add_reason(~working["year"].between(1900, 2100), "invalid_year")
    add_reason(working["country_name"].isna() | (working["country_name"] == ""), "missing_country_name")
    add_reason(working["region"].isna() | (working["region"] == ""), "missing_or_noncountry_region_identifier")
    add_reason(working["income_group"].isna() | (working["income_group"] == ""), "missing_or_noncountry_income_identifier")

    duplicates_mask = working.duplicated(["country_code", "year"], keep="first")
    add_reason(duplicates_mask, "duplicate_country_year")

    target_valid = working["target"].isin([0, 1])
    add_reason(~target_valid, "invalid_target_value")
    label_ok = (
        ((working["target"] == 1) & (working["target_label"] == "Positive Growth"))
        | ((working["target"] == 0) & (working["target_label"] == "Zero/Negative Growth"))
    )
    add_reason(~label_ok, "inconsistent_target_label")
    outcome_valid = working["gdp_growth_pct"].notna()
    add_reason(~outcome_valid, "missing_gdp_growth_outcome")
    sign_ok = (
        ((working["gdp_growth_pct"] > 0) & (working["target"] == 1))
        | ((working["gdp_growth_pct"] <= 0) & (working["target"] == 0))
    )
    add_reason(~sign_ok.fillna(False), "outcome_target_sign_mismatch")

    observed_lag_count = working[RAW_FEATURES].notna().sum(axis=1)
    insufficient_lag = observed_lag_count < 3
    add_reason(insufficient_lag, "insufficient_lag_features_lt3")
    add_reason(
        working["n_observed_lag_features"].notna()
        & (working["n_observed_lag_features"].astype(int) != observed_lag_count),
        "n_observed_lag_feature_count_recomputed",
    )

    any_unusable = pd.Series(False, index=working.index)
    for mask in unusable_masks.values():
        any_unusable |= mask.fillna(False)
    cleaned = working.loc[~any_unusable].copy()
    # Recompute using the uploaded values rather than trusting the attribute blindly.
    cleaned["n_observed_lag_features"] = cleaned[RAW_FEATURES].notna().sum(axis=1).astype(int)
    cleaned["split"] = cleaned["year"].astype(int).map(_year_to_split)
    original_split_mismatch = int(
        working.loc[~any_unusable, "split"].fillna("").astype(str).ne(
            working.loc[~any_unusable, "year"].astype(int).map(_year_to_split)
        ).sum()
    )
    cleaned = cleaned.sort_values(["country_code", "year"]).reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No usable historical rows remain after preprocessing.")
    if cleaned["country_code"].nunique() < 2:
        raise ValueError("Uploaded historical dataset has too few usable countries for the KDD workflow.")
    if cleaned["target"].nunique() < 2:
        raise ValueError("Both target classes are required for classification evaluation.")

    missing_rows = []
    label_map = {
        "gdp_growth_pct": "Current-year real GDP growth (outcome)",
        "target": "Binary target",
        **{feature: label for feature, label, _ in FEATURE_DEFINITIONS},
    }
    for column in ["gdp_growth_pct"] + RAW_FEATURES:
        series = pd.to_numeric(cleaned[column], errors="coerce")
        observed = series.dropna()
        missing_rows.append({
            "column": column,
            "indicator": label_map.get(column, column),
            "rows": int(len(cleaned)),
            "missing_count": int(series.isna().sum()),
            "missing_pct": float(series.isna().mean() * 100) if len(cleaned) else 0.0,
            "observed_count": int(len(observed)),
            "observed_min": float(observed.min()) if len(observed) else None,
            "observed_median": float(observed.median()) if len(observed) else None,
            "observed_max": float(observed.max()) if len(observed) else None,
        })
    missing_table = pd.DataFrame(missing_rows)

    outlier_columns = list(RAW_FEATURES)
    outlier_table, outlier_summary = _iqr_outlier_summary(cleaned, outlier_columns, label_map)
    outcome_outlier_table, outcome_outlier_summary = _iqr_outlier_summary(
        cleaned, ["gdp_growth_pct"], label_map
    )

    split_counts = cleaned["split"].value_counts().to_dict()
    quality = {
        "raw_rows": initial_rows,
        "usable_rows": int(len(cleaned)),
        "unusable_rows": int(initial_rows - len(cleaned)),
        "unusable_pct": float((initial_rows - len(cleaned)) / initial_rows * 100) if initial_rows else 0.0,
        "unusable_reasons": {name: int(count) for name, count in reason_counts.items()},
        "duplicate_country_year_rows_detected": int(duplicates_mask.sum()),
        "duplicate_country_year_rows_removed": int(duplicates_mask.sum()),
        "duplicate_policy": "keep first occurrence after sorting by country_code and year",
        "invalid_country_code_rows": int(reason_counts.get("invalid_country_code", 0)),
        "invalid_year_rows": int(reason_counts.get("invalid_year", 0)),
        "missing_outcome_rows": int(reason_counts.get("missing_gdp_growth_outcome", 0)),
        "insufficient_lag_feature_rows": int(reason_counts.get("insufficient_lag_features_lt3", 0)),
        "label_sign_mismatch_rows": int(reason_counts.get("outcome_target_sign_mismatch", 0) + reason_counts.get("inconsistent_target_label", 0)),
        "original_split_mismatches_recomputed": original_split_mismatch,
        "countries": int(cleaned["country_code"].nunique()),
        "year_min": int(cleaned["year"].min()),
        "year_max": int(cleaned["year"].max()),
        "target_counts": {
            "Positive Growth": int((cleaned["target"] == 1).sum()),
            "Zero/Negative Growth": int((cleaned["target"] == 0).sum()),
        },
        "target_pct": {
            "Positive Growth": float((cleaned["target"] == 1).mean() * 100),
            "Zero/Negative Growth": float((cleaned["target"] == 0).mean() * 100),
        },
        "split_counts": {
            split: int(split_counts.get(split, 0)) for split in ["train", "validation", "test"]
        },
        "missing_table": missing_table,
        "outlier_table": outlier_table,
        "outlier_summary": outlier_summary,
        "outcome_outlier_table": outcome_outlier_table,
        "outcome_outlier_summary": outcome_outlier_summary,
        "treatment": {
            "missing_features": "Rows with fewer than 3 observed lagged predictors are unusable and excluded; remaining missing values are handled inside the saved classification preprocessing pipeline and excluded from complete-case association mining. No imputation is fit on uploaded data.",
            "outliers": "Reported with IQR diagnostics and retained without removal or capping to preserve genuine historical macroeconomic extremes.",
            "duplicates": "Duplicate country-year rows are identified and only the first occurrence is retained.",
            "identifiers": "Country codes must be three uppercase letters, years must be valid, and every retained row must represent an individual country with region and income-group metadata.",
        },
    }
    return {"cleaned": cleaned, "quality": quality, "raw": working}


def _preprocess_wdi_wide(frame: pd.DataFrame, indicator: str, role: str) -> dict:
    years = year_columns(frame)
    numeric_matrix = frame[years].apply(pd.to_numeric, errors="coerce")
    missing_cells = int(numeric_matrix.isna().sum().sum())
    total_cells = int(numeric_matrix.size)
    observed = numeric_matrix.stack().dropna()
    long = _wide_to_long_indicator(frame, indicator)
    observed_long = long.dropna(subset=[indicator])
    outlier_table, outlier_summary = _iqr_outlier_summary(observed_long, [indicator], {indicator: indicator})
    return {
        "role": role,
        "indicator": indicator,
        "entities": int(frame["Country Code"].nunique()),
        "year_min": min(int(year) for year in years),
        "year_max": max(int(year) for year in years),
        "year_count": len(years),
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_pct": float(missing_cells / total_cells * 100) if total_cells else 0.0,
        "observed_cells": int(observed.shape[0]),
        "observed_min": float(observed.min()) if len(observed) else None,
        "observed_max": float(observed.max()) if len(observed) else None,
        "long_rows_with_observation": int(len(observed_long)),
        "duplicates_dropped": int(long.duplicated(["Country Code", "Year"]).sum()),
        "outlier_table": outlier_table,
        "outlier_summary": outlier_summary,
        "long": long,
    }


def _persist_databases(results: dict, db_dir: Path | None = None) -> dict:
    db_dir = Path(db_dir) if db_dir is not None else DATABASE_DIR
    db_dir.mkdir(parents=True, exist_ok=True)
    warehouse_path = db_dir / "business_warehouse.db"
    mart_path = db_dir / "economic_analysis_mart.db"
    integrated = results["integrated"]
    metadata = _load_world_bank_metadata()
    historical_regions = {
        str(row["country_code"]): {
            "region": None if pd.isna(row["region"]) else str(row["region"]),
            "income_group": None if pd.isna(row["income_group"]) else str(row["income_group"]),
        }
        for _, row in results["preparation"]["cleaned_historical"][["country_code", "region", "income_group"]].drop_duplicates("country_code").iterrows()
    }
    dim_country = _classify_entities(integrated, metadata, historical_regions)
    dim_year = integrated[["Year"]].dropna().drop_duplicates().sort_values("Year").copy()
    dim_year["Year"] = dim_year["Year"].astype(int)
    if integrated.duplicated(subset=["Country Code", "Year"]).any():
        raise ValueError("Integrated dataset contains duplicate country-year keys.")
    if dim_country["Country_Code"].duplicated().any():
        raise ValueError("Dim_Country contains duplicate keys.")
    fact = integrated[["Country Code", "Year"] + MART_MEASURES].copy()
    fact["Country Code"] = fact["Country Code"].astype(str).str.strip()
    fact["Year"] = fact["Year"].astype(int)
    if fact.duplicated(subset=["Country Code", "Year"]).any():
        raise ValueError("Fact records contain duplicate country-year keys.")
    if not set(fact["Country Code"]).issubset(set(dim_country["Country_Code"])):
        raise ValueError("Fact country codes are missing from Dim_Country.")
    if not set(fact["Year"]).issubset(set(dim_year["Year"])):
        raise ValueError("Fact years are missing from Dim_Year.")

    # Warehouse database: separate file, staging tables + dimensions + fact.
    tmp_warehouse = warehouse_path.with_suffix(".db.tmp")
    if tmp_warehouse.exists():
        tmp_warehouse.unlink()
    connection = None
    try:
        connection = sqlite3.connect(tmp_warehouse)
        staging_frames = {
            "staging_historical_kdd_dataset": results["preparation"]["cleaned_historical"],
            "staging_wb_inflation": results["preparation"]["inflation_raw"],
            "staging_wb_private_sector_credit": results["preparation"]["credit_raw"],
        }
        for table, frame in staging_frames.items():
            frame.to_sql(table, connection, if_exists="replace", index=False)
        dim_country_out = dim_country.rename(columns={
            "Country_Code": "Country Code", "Country_Name": "Country Name",
            "Region": "Region", "Income_Group": "Income_Group", "Entity_Type": "Entity_Type",
        })
        # Keep the original warehouse dimension column names used by prior tasks.
        dim_country_wh = dim_country[["Country_Code", "Country_Name"]].rename(
            columns={"Country_Code": "Country Code", "Country_Name": "Country Name"}
        )
        dim_country_wh.to_sql("dim_country", connection, if_exists="replace", index=False)
        dim_year.rename(columns={"Year": "Year"}).to_sql("dim_year", connection, if_exists="replace", index=False)
        fact_wh = integrated[["Country Code", "Year"] + MART_MEASURES].copy()
        fact_wh.to_sql("fact_economic_indicators", connection, if_exists="replace", index=False)
        connection.commit()
        connection.close()
        connection = None
        if warehouse_path.exists():
            warehouse_path.unlink()
        tmp_warehouse.replace(warehouse_path)
    finally:
        if connection is not None:
            connection.close()
        if tmp_warehouse.exists():
            tmp_warehouse.unlink()

    # Economic Analysis Data Mart: separate SQLite schema with constraints/views.
    tmp_mart = mart_path.with_suffix(".db.tmp")
    if tmp_mart.exists():
        tmp_mart.unlink()
    connection = None
    try:
        connection = sqlite3.connect(tmp_mart)
        connection.execute("PRAGMA foreign_keys = ON")
        for statement in MART_SCHEMA_SQL:
            connection.execute(statement)
        connection.executemany(
            "INSERT INTO Dim_Country (Country_Code, Country_Name, Region, Income_Group, Entity_Type) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    row["Country_Code"], row["Country_Name"],
                    None if pd.isna(row["Region"]) else row["Region"],
                    None if pd.isna(row["Income_Group"]) else row["Income_Group"],
                    row["Entity_Type"],
                )
                for _, row in dim_country.iterrows()
            ],
        )
        connection.executemany(
            "INSERT INTO Dim_Year (Year) VALUES (?)",
            [(int(year),) for year in dim_year["Year"].tolist()],
        )
        connection.executemany(
            "INSERT INTO Fact_Economic_Indicators (Country_Code, Year, GDP_Growth, Inflation, Private_Sector_Credit) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    row["Country Code"], int(row["Year"]),
                    None if pd.isna(row["GDP Growth"]) else float(row["GDP Growth"]),
                    None if pd.isna(row["Inflation"]) else float(row["Inflation"]),
                    None if pd.isna(row["Private Sector Credit"]) else float(row["Private Sector Credit"]),
                )
                for _, row in fact.iterrows()
            ],
        )
        connection.commit()
        fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
        if fk_issues:
            raise ValueError(f"Data mart foreign-key check failed with {len(fk_issues)} issue(s).")
        connection.close()
        connection = None
        if mart_path.exists():
            mart_path.unlink()
        tmp_mart.replace(mart_path)
    finally:
        if connection is not None:
            connection.close()
        if tmp_mart.exists():
            tmp_mart.unlink()

    validation = validate_databases(db_dir)
    results["databases"] = {
        "warehouse_path": str(warehouse_path),
        "mart_path": str(mart_path),
        "validation": validation,
    }
    return results["databases"]


def validate_databases(db_dir: Path | None = None) -> dict:
    db_dir = Path(db_dir) if db_dir is not None else DATABASE_DIR
    warehouse_path = db_dir / "business_warehouse.db"
    mart_path = db_dir / "economic_analysis_mart.db"
    report = {"warehouse": {}, "mart": {}, "errors": []}
    if warehouse_path.exists():
        connection = sqlite3.connect(warehouse_path)
        try:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
                connection,
            )["name"].tolist()
            report["warehouse"]["tables"] = tables
            report["warehouse"]["row_counts"] = {
                table: int(pd.read_sql_query(f'SELECT COUNT(*) AS n FROM "{table}"', connection)["n"].iloc[0])
                for table in tables
            }
            if "fact_economic_indicators" in tables:
                report["warehouse"]["fact_rows"] = report["warehouse"]["row_counts"]["fact_economic_indicators"]
                report["warehouse"]["duplicate_fact_keys"] = int(pd.read_sql_query(
                    "SELECT COUNT(*) AS n FROM (SELECT \"Country Code\", Year, COUNT(*) AS c FROM fact_economic_indicators GROUP BY \"Country Code\", Year HAVING c > 1)",
                    connection,
                )["n"].iloc[0])
                report["warehouse"]["all_measures_null_rows"] = int(pd.read_sql_query(
                    "SELECT COUNT(*) AS n FROM fact_economic_indicators WHERE \"GDP Growth\" IS NULL AND Inflation IS NULL AND \"Private Sector Credit\" IS NULL",
                    connection,
                )["n"].iloc[0])
                report["warehouse"]["orphan_country_keys"] = int(pd.read_sql_query(
                    "SELECT COUNT(*) AS n FROM fact_economic_indicators f LEFT JOIN dim_country c ON c.\"Country Code\" = f.\"Country Code\" WHERE c.\"Country Code\" IS NULL",
                    connection,
                )["n"].iloc[0])
                report["warehouse"]["orphan_year_keys"] = int(pd.read_sql_query(
                    "SELECT COUNT(*) AS n FROM fact_economic_indicators f LEFT JOIN dim_year y ON y.Year = f.Year WHERE y.Year IS NULL",
                    connection,
                )["n"].iloc[0])
        finally:
            connection.close()
    else:
        report["errors"].append("Warehouse database file does not exist.")
    if mart_path.exists():
        connection = sqlite3.connect(mart_path)
        try:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
                connection,
            )["name"].tolist()
            report["mart"]["tables"] = tables
            report["mart"]["row_counts"] = {
                table: int(pd.read_sql_query(f'SELECT COUNT(*) AS n FROM "{table}"', connection)["n"].iloc[0])
                for table in tables
            }
            report["mart"]["fact_rows"] = report["mart"]["row_counts"].get("Fact_Economic_Indicators", 0)
            report["mart"]["duplicate_fact_keys"] = int(pd.read_sql_query(
                "SELECT COUNT(*) AS n FROM (SELECT Country_Code, Year, COUNT(*) AS c FROM Fact_Economic_Indicators GROUP BY Country_Code, Year HAVING c > 1)",
                connection,
            )["n"].iloc[0])
            report["mart"]["foreign_key_violations"] = int(len(connection.execute("PRAGMA foreign_key_check").fetchall()))
            report["mart"]["country_entity_types"] = {
                row[0]: int(row[1])
                for row in connection.execute(
                    "SELECT Entity_Type, COUNT(*) FROM Dim_Country GROUP BY Entity_Type ORDER BY Entity_Type"
                ).fetchall()
            }
            report["mart"]["country_view_rows"] = int(pd.read_sql_query(
                "SELECT COUNT(*) AS n FROM VW_Country_Economic_Indicators", connection
            )["n"].iloc[0])
            report["mart"]["aggregate_view_rows"] = int(pd.read_sql_query(
                "SELECT COUNT(*) AS n FROM VW_Regional_Economic_Indicators", connection
            )["n"].iloc[0])
            report["mart"]["all_measures_null_rows"] = int(pd.read_sql_query(
                "SELECT COUNT(*) AS n FROM Fact_Economic_Indicators WHERE GDP_Growth IS NULL AND Inflation IS NULL AND Private_Sector_Credit IS NULL",
                connection,
            )["n"].iloc[0])
            report["mart"]["year_min"] = int(pd.read_sql_query("SELECT MIN(Year) AS y FROM Dim_Year", connection)["y"].iloc[0])
            report["mart"]["year_max"] = int(pd.read_sql_query("SELECT MAX(Year) AS y FROM Dim_Year", connection)["y"].iloc[0])
            report["mart"]["missing_preserved"] = bool(report["mart"]["all_measures_null_rows"] == 0)
        finally:
            connection.close()
    else:
        report["errors"].append("Data mart database file does not exist.")
    return report


def reset_databases(db_dir: Path | None = None) -> None:
    db_dir = Path(db_dir) if db_dir is not None else DATABASE_DIR
    for filename in ["business_warehouse.db", "economic_analysis_mart.db"]:
        path = db_dir / filename
        if not path.exists():
            continue
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA foreign_keys = OFF")
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
                connection,
            )["name"].tolist()
            for table in tables:
                connection.execute(f'DELETE FROM "{table}"')
            connection.commit()
        finally:
            connection.close()


def _build_interpretation(results: dict) -> dict:
    from sklearn.metrics import accuracy_score

    quality = results["preparation"]["quality"]
    classification = results["classification"]
    assoc = results["association"]
    report = assoc["report"]
    metrics = classification["metrics"]
    selected = classification["info"]["selected_model"]
    selected_label = classification["info"]["selected_model_label"]
    dt_val = metrics["decision_tree"]["validation"]
    dt_test = metrics["decision_tree"]["test"]
    rf_val = metrics["random_forest"]["validation"]
    rf_test = metrics["random_forest"]["test"]
    baseline_val = metrics["baseline_majority"]["validation"]
    baseline_test = metrics["baseline_majority"]["test"]
    selected_val = metrics[selected]["validation"]
    selected_test = metrics[selected]["test"]

    data_quality_findings = [
        (
            f"The uploaded historical panel contains {quality['raw_rows']:,} raw rows across "
            f"{quality['countries']} countries ({quality['year_min']}–{quality['year_max']}); "
            f"{quality['usable_rows']:,} rows remained usable after validation "
            f"({quality['unusable_rows']:,} unusable, {quality['unusable_pct']:.2f}%)."
        ),
        (
            f"Duplicate country-year rows detected: {quality['duplicate_country_year_rows_detected']}; "
            f"rows with fewer than 3 observed lagged predictors excluded: {quality['insufficient_lag_feature_rows']}; "
            f"label/outcome inconsistencies: {quality['label_sign_mismatch_rows']}; "
            f"recomputed chronological split mismatches: {quality['original_split_mismatches_recomputed']}."
        ),
        (
            f"IQR diagnostics flag {quality['outlier_summary']['outlier_cells']:,} outlier cells across "
            f"{quality['outlier_summary']['unique_rows_with_outliers']:,} rows "
            f"({quality['outlier_summary']['rows_with_outliers_pct']:.2f}%); these are reported and retained, not capped or removed."
        ),
        (
            "WDI inflation and private-sector credit series were validated and integrated on Country Code + Year; "
            f"inflation missing cells: {results['preparation']['inflation_quality']['missing_pct']:.2f}%, "
            f"private-sector credit missing cells: {results['preparation']['credit_quality']['missing_pct']:.2f}%. "
            "Missing measures remain SQL NULL in the warehouse and mart."
        ),
    ]

    top_dt_features = classification["feature_importance"].get("decision_tree")
    top_feature_text = ""
    if top_dt_features is not None and len(top_dt_features):
        top_items = top_dt_features.head(3)
        top_feature_text = "; ".join(
            f"{row['feature']} ({row['importance']:.4f})" for _, row in top_items.iterrows()
        )
    classification_findings = [
        (
            f"Saved {selected_label} model reused without retraining: validation accuracy "
            f"{selected_val['accuracy']:.4f}, balanced accuracy {selected_val['balanced_accuracy']:.4f}, "
            f"macro F1 {selected_val['macro_f1']:.4f}; test accuracy {selected_test['accuracy']:.4f}, "
            f"balanced accuracy {selected_test['balanced_accuracy']:.4f}, macro F1 {selected_test['macro_f1']:.4f}."
        ),
        (
            f"Majority baseline (majority class learned from the current training split: "
            f"{classification['info']['majority_baseline']['majority_class_label']}) test macro F1 "
            f"{baseline_test['macro_f1']:.4f} and balanced accuracy {baseline_test['balanced_accuracy']:.4f}; "
            f"the model's minority-class (Zero/Negative Growth) test recall is "
            f"{selected_test['zero_negative_growth']['recall']:.4f} versus baseline "
            f"{baseline_test['zero_negative_growth']['recall']:.4f}."
        ),
        (
            f"Decision Tree test macro F1 {dt_test['macro_f1']:.4f} versus Random Forest "
            f"{rf_test['macro_f1']:.4f}; validation macro F1 was {dt_val['macro_f1']:.4f} (Decision Tree) "
            f"versus {rf_val['macro_f1']:.4f} (Random Forest)."
        ),
        (
            f"Top saved Decision Tree feature importances: {top_feature_text or 'not available'}."
        ),
        (
            f"Training vs test accuracy gap: Decision Tree "
            f"{metrics['decision_tree']['train']['accuracy']:.4f} → {dt_test['accuracy']:.4f}; "
            f"Random Forest {metrics['random_forest']['train']['accuracy']:.4f} → {rf_test['accuracy']:.4f}."
        ),
    ]
    if rf_test["accuracy"] < metrics["random_forest"]["train"]["accuracy"] - 0.15:
        classification_findings.append(
            "The saved Random Forest shows a large train-to-test accuracy gap, consistent with overfitting; "
            "the reference workflow selected the Decision Tree on validation macro F1."
        )

    rules = assoc["filtered_rules"]
    by_outcome = report["counts"]["by_outcome"]
    association_findings = []
    for outcome in OUTCOME_ITEMS:
        count = int(by_outcome[outcome]["count"])
        subset = rules.loc[rules["outcome"] == outcome].sort_values("rank_within_outcome")
        if count and len(subset):
            top = subset.iloc[0]
            association_findings.append(
                f"{outcome.replace(f'{OUTCOME_NAME}=', '')}: {count} filtered rule(s); top-ranked: "
                f"{top['antecedents']} -> {top['consequents']} "
                f"(support {top['support'] * 100:.2f}%, confidence {top['confidence'] * 100:.1f}%, "
                f"lift {top['lift']:.2f}, N={int(top['n_observations'])})."
            )
        else:
            association_findings.append(f"{outcome.replace(f'{OUTCOME_NAME}=', '')}: no filtered rules in this execution.")
    dataset = report["dataset"]
    dominance = report["dominance_summary"]
    association_findings.extend([
        (
            f"Apriori was executed fresh on the uploaded data: {report['counts']['frequent_itemsets']:,} frequent itemsets, "
            f"{report['counts']['generated_rules']:,} generated rules, {report['counts']['filtered_ranked_rules']:,} "
            f"filtered/ranked outcome-consequent rules (min support {MIN_SUPPORT}, min confidence {MIN_CONFIDENCE}, min lift {MIN_LIFT})."
        ),
        (
            f"Complete-case mining retained {dataset['analysis_rows']:,} of {dataset['raw_rows']:,} rows "
            f"({dataset['analysis_rows'] / dataset['raw_rows'] * 100:.2f}%), covering "
            f"{dataset['analysis_countries']} of {dataset['raw_countries']} countries and "
            f"{dataset['year_min']}–{dataset['year_max']}."
        ),
        (
            f"Dominance diagnostics: max top-country share {dominance['max_top_country_share'] * 100:.1f}%, "
            f"max top-decade share {dominance['max_top_decade_share'] * 100:.1f}%, "
            f"max top-year share {dominance['max_top_year_share'] * 100:.1f}%; "
            f"{dominance['rules_with_top_country_share_over_20pct']} rule(s) exceed 20% top-country share and "
            f"{dominance['rules_with_top_decade_share_over_50pct']} exceed 50% top-decade share."
        ),
    ])

    sensitivity = assoc["sensitivity"]
    if sensitivity is not None and len(sensitivity):
        support_rows = sensitivity[sensitivity["parameter_tested"] == "min_support"].sort_values("min_support")
        if len(support_rows) >= 2:
            strictest = support_rows.iloc[-1]
            base = support_rows.iloc[0]
            association_findings.append(
                f"Threshold sensitivity: filtered rules fall from {int(base['final_rules'])} at "
                f"min support {base['min_support']} to {int(strictest['final_rules'])} at min support "
                f"{strictest['min_support']} (Negative/Zero rules {int(base['negative_zero_rules'])} → "
                f"{int(strictest['negative_zero_rules'])}), indicating sensitivity of rarer patterns."
            )

    limitations = [
        "Classification metrics evaluate saved reference models on the uploaded panel's chronological splits; "
        "they do not constitute retraining or prove causal relationships.",
        "Historical lagged predictors have substantial missingness; the saved classification pipeline imputes "
        "using training-reference medians, while Apriori uses complete-case deletion, so the two analyses use different samples.",
        "Association rules are descriptive, sample-dependent, and not causal; complete-case selection can bias "
        "toward better-reporting countries and later years.",
        "Outliers are retained because extreme macroeconomic episodes are real historical observations; "
        "metrics and rules can be sensitive to them.",
        "World Bank historical values include revisions and provisional recent-year values; results are conditional "
        "on the uploaded dataset versions.",
        "Apriori thresholds are fixed by the established methodology; threshold sensitivity shows how counts change "
        "under stricter support/confidence settings.",
        "The saved model schema requires exactly the eight lagged macroeconomic features; if uploaded data use a different "
        "feature schema, the saved model cannot be applied.",
    ]

    implications = [
        "Classification provides a reproducible screening view of whether lagged macroeconomic conditions are associated "
        "with positive versus zero/negative GDP growth, but minority-class recall and class imbalance limit operational use.",
        "Association rules highlight recurring combinations of prior-year growth, inflation, private credit, unemployment, "
        "and exports linked to growth categories; these patterns are candidates for further investigation, not causal claims.",
        "Data-quality reporting shows where incomplete reporting constrains analysis, especially for associations involving "
        "lagged labor-market and credit indicators.",
        "The warehouse and data mart preserve country-year measures for business intelligence queries over the uploaded "
        "historical coverage while keeping missing values distinct from zero.",
    ]

    return {
        "data_quality_findings": data_quality_findings,
        "classification_findings": classification_findings,
        "association_findings": association_findings,
        "limitations": limitations,
        "business_implications": implications,
        "generated_from_execution_id": results.get("execution_id"),
    }


def execution_summary_payload(results: dict) -> dict:
    """Build a JSON-serializable summary of an execution without raw row frames."""
    quality = results["preparation"]["quality"]
    quality_payload = {
        key: value for key, value in quality.items()
        if key not in {"missing_table", "outlier_table", "outcome_outlier_table"}
    }
    quality_payload["missing_table"] = quality["missing_table"].to_dict(orient="records")
    quality_payload["outlier_table"] = quality["outlier_table"].to_dict(orient="records")
    quality_payload["outcome_outlier_table"] = quality["outcome_outlier_table"].to_dict(orient="records")
    inflation_quality = {
        key: value for key, value in results["preparation"]["inflation_quality"].items()
        if key != "outlier_table"
    }
    inflation_quality["outlier_table"] = results["preparation"]["inflation_quality"]["outlier_table"].to_dict(orient="records")
    credit_quality = {
        key: value for key, value in results["preparation"]["credit_quality"].items()
        if key != "outlier_table"
    }
    credit_quality["outlier_table"] = results["preparation"]["credit_quality"]["outlier_table"].to_dict(orient="records")
    payload = {
        "execution_id": results["execution_id"],
        "started_at": results["started_at"],
        "completed_at": results["completed_at"],
        "artifacts_dir": results.get("artifacts_dir"),
        "validation": {
            "signature": results["validation"].get("signature"),
            "content_manifest": results["validation"].get("content_manifest"),
            "errors": results["validation"].get("errors"),
        },
        "selection": results["selection"],
        "preparation": {
            "quality": quality_payload,
            "inflation_quality": inflation_quality,
            "credit_quality": credit_quality,
            "cross_checks": results["preparation"]["cross_checks"],
        },
        "transformation": results["transformation"],
        "classification": {
            "info": results["classification"]["info"],
            "metrics": results["classification"]["metrics"],
        },
        "association": {
            "report": results["association"]["report"],
            "config": results["association"]["config"],
            "thresholds": results["association"]["thresholds"],
        },
        "pipeline_meta": results["pipeline_meta"],
        "databases": results["databases"],
        "interpretation": results["interpretation"],
        "verification": results["verification"],
    }
    return _json_native(payload)


def persist_execution_artifacts(results: dict, base_dir: Path | None = None) -> str:
    """Persist isolated per-execution outputs under data/execution_runs/<execution_id>."""
    if base_dir is None:
        base_dir = Path(os.environ.get("KDD_EXECUTION_RUNS_DIR", str(PROJECT_ROOT / "data" / "execution_runs")))
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    run_dir = base_dir / str(results["execution_id"])
    if run_dir.exists():
        shutil.rmtree(run_dir)
    temp_dir = base_dir / f".{results['execution_id']}.tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    try:
        (temp_dir / "execution_summary.json").write_text(
            json.dumps(execution_summary_payload(results), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        quality = results["preparation"]["quality"]
        quality["missing_table"].to_csv(temp_dir / "historical_missing_values.csv", index=False)
        quality["outlier_table"].to_csv(temp_dir / "historical_feature_outliers.csv", index=False)
        results["classification"]["metrics_frame"].to_csv(temp_dir / "classification_metrics.csv", index=False)
        results["classification"]["predictions"]["test"].to_csv(temp_dir / "classification_test_predictions.csv", index=False)
        results["association"]["filtered_rules"].to_csv(temp_dir / "association_filtered_rules.csv", index=False)
        results["association"]["dominance"].to_csv(temp_dir / "association_dominance.csv", index=False)
        results["association"]["sensitivity"].to_csv(temp_dir / "association_sensitivity.csv", index=False)
        (temp_dir / "association_report.json").write_text(
            json.dumps(_json_native(results["association"]["report"]), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        results["preparation"]["cleaned_historical"].to_csv(temp_dir / "cleaned_historical_dataset.csv", index=False)
        results["integrated"].to_csv(temp_dir / "integrated_economic_dataset.csv", index=False)
        temp_dir.replace(run_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
    return str(run_dir)


def run_kdd_pipeline(uploaded_files, execution_id: str | None = None, db_dir: Path | None = None, artifact_dir: Path | None = None) -> dict:
    """Execute the complete KDD workflow on three validated uploaded payloads."""
    execution_id = execution_id or uuid.uuid4().hex[:12]
    started_at = utc_now_iso()
    validation = validate_uploads(uploaded_files)
    if not validation["all_valid"]:
        raise DatasetValidationError(
            "Uploaded datasets did not pass content validation: " + "; ".join(validation["errors"])
        )
    payloads = resolve_uploaded_payloads(uploaded_files, validation)

    historical_raw = read_historical_frame(
        payloads["historical"]["content"], payloads["historical"]["name"]
    )
    inflation_raw = read_wdi_wide_frame(payloads["inflation"]["content"])
    credit_raw = read_wdi_wide_frame(payloads["private_sector_credit"]["content"])

    # Stage 1: Data Selection
    selection = {
        "historical_dataset": {
            "file_name": payloads["historical"]["name"],
            "sha256": payloads["historical"]["sha256"],
            "rows": int(len(historical_raw)),
            "attributes": int(historical_raw.shape[1]),
            "countries": int(historical_raw["country_code"].astype(str).str.strip().nunique()),
            "year_min": int(pd.to_numeric(historical_raw["year"], errors="coerce").min()),
            "year_max": int(pd.to_numeric(historical_raw["year"], errors="coerce").max()),
            "indicators": ["GDP growth outcome", "8 lagged macroeconomic predictors", "target", "region", "income group"],
            "attributes_selected": HISTORICAL_COLUMNS,
        },
        "inflation_dataset": {
            "file_name": payloads["inflation"]["name"],
            "sha256": payloads["inflation"]["sha256"],
            "indicator_code": "FP.CPI.TOTL.ZG",
            "rows": int(len(inflation_raw)),
            "attributes": int(inflation_raw.shape[1]),
            "entities": int(inflation_raw["Country Code"].nunique()),
            "year_min": min(int(year) for year in year_columns(inflation_raw)),
            "year_max": max(int(year) for year in year_columns(inflation_raw)),
        },
        "private_sector_credit_dataset": {
            "file_name": payloads["private_sector_credit"]["name"],
            "sha256": payloads["private_sector_credit"]["sha256"],
            "indicator_code": "FS.AST.PRVT.GD.ZS",
            "rows": int(len(credit_raw)),
            "attributes": int(credit_raw.shape[1]),
            "entities": int(credit_raw["Country Code"].nunique()),
            "year_min": min(int(year) for year in year_columns(credit_raw)),
            "year_max": max(int(year) for year in year_columns(credit_raw)),
        },
        "common_identifiers": ["Country Code / country_code", "Year / year"],
        "entity_scope": "World Bank entities in official WDI files; historical mining retains individual countries only",
        "temporal_scope": "1960–2025 for official WDI series; prepared historical mining panel 1961–2025",
    }

    # Stage 2: Data Preprocessing
    prep_hist = _preprocess_historical(historical_raw)
    cleaned = prep_hist["cleaned"]
    inflation_quality = _preprocess_wdi_wide(inflation_raw, "Inflation", "inflation")
    credit_quality = _preprocess_wdi_wide(credit_raw, "Private Sector Credit", "private_sector_credit")

    # Validate lag consistency between prepared historical panel and uploaded annual WDI series.
    inflation_long = inflation_quality.pop("long")
    credit_long = credit_quality.pop("long")
    cross_checks = {}
    for name, long_frame, measure, lag_col in [
        ("inflation", inflation_long, "Inflation", "inflation_lag1_pct"),
        ("private_sector_credit", credit_long, "Private Sector Credit", "credit_lag1_pct_gdp"),
    ]:
        lag_lookup = long_frame.copy()
        lag_lookup["year"] = lag_lookup["Year"] + 1
        comparison = cleaned[["country_code", "year", lag_col]].merge(
            lag_lookup[["Country Code", "year", measure]].rename(columns={"Country Code": "country_code"}),
            on=["country_code", "year"], how="inner",
        )
        comparison["diff"] = comparison[lag_col] - comparison[measure]
        tolerance = 1e-6
        comparable = comparison.dropna(subset=[lag_col, measure]).copy()
        observed_pairs = int(len(comparable))
        matched = int((comparable["diff"].abs() <= tolerance).sum()) if observed_pairs else 0
        cross_checks[name] = {
            "overlap_rows": int(len(comparison)),
            "observed_pairs": observed_pairs,
            "missing_pairs": int(len(comparison) - observed_pairs),
            "matching_values": matched,
            "mismatched_values": int(observed_pairs - matched),
            "matching_pct": float(matched / observed_pairs * 100) if observed_pairs else 0.0,
            "max_abs_diff": float(comparable["diff"].abs().max()) if observed_pairs else 0.0,
            "all_observed_values_match": bool(observed_pairs > 0 and matched == observed_pairs),
            "lag_rule": "uploaded official year t-1 value compared with prepared historical lagged column at year t (missing pairs excluded from the match rate)",
        }

    # Stage 3: Data Transformation - integration and analytical structures.
    historical_country_names = cleaned[["country_code", "country_name"]].drop_duplicates("country_code").rename(
        columns={"country_code": "Country Code", "country_name": "Country Name"}
    )
    gdp_long = cleaned[["country_code", "country_name", "year", "gdp_growth_pct"]].rename(
        columns={
            "country_code": "Country Code", "country_name": "Country Name",
            "year": "Year", "gdp_growth_pct": "GDP Growth",
        }
    )
    gdp_long = gdp_long.drop_duplicates(["Country Code", "Year"]).copy()
    inflation_integration = inflation_long.rename(columns={"Inflation": "Inflation"})
    credit_integration = credit_long.rename(columns={"Private Sector Credit": "Private Sector Credit"})
    key_columns = ["Country Code", "Year"]
    integrated = gdp_long[key_columns + ["Country Name", "GDP Growth"]].merge(
        inflation_integration[key_columns + ["Country Name", "Inflation"]],
        on=key_columns, how="outer", suffixes=("", "_inf"),
    )
    integrated["Country Name"] = integrated["Country Name"].where(
        integrated["Country Name"].notna() & (integrated["Country Name"] != ""),
        integrated.get("Country Name_inf"),
    )
    if "Country Name_inf" in integrated.columns:
        integrated = integrated.drop(columns=["Country Name_inf"])
    integrated = integrated.merge(
        credit_integration[key_columns + ["Country Name", "Private Sector Credit"]],
        on=key_columns, how="outer", suffixes=("", "_credit"),
    )
    integrated["Country Name"] = integrated["Country Name"].where(
        integrated["Country Name"].notna() & (integrated["Country Name"] != ""),
        integrated.get("Country Name_credit"),
    )
    if "Country Name_credit" in integrated.columns:
        integrated = integrated.drop(columns=["Country Name_credit"])
    # Fill any remaining names from either official file lookup.
    name_lookup = pd.concat(
        [
            inflation_raw[["Country Code", "Country Name"]],
            credit_raw[["Country Code", "Country Name"]],
            historical_country_names,
        ],
        ignore_index=True,
    )
    name_lookup["Country Code"] = name_lookup["Country Code"].astype("string").str.strip()
    name_lookup["Country Name"] = name_lookup["Country Name"].astype("string").str.strip()
    name_lookup = name_lookup.dropna().drop_duplicates("Country Code", keep="first")
    integrated["Country Name"] = integrated["Country Name"].fillna(
        integrated["Country Code"].map(name_lookup.set_index("Country Code")["Country Name"])
    )
    integrated = integrated.dropna(subset=["Country Name"])
    integrated["Country Code"] = integrated["Country Code"].astype(str).str.strip()
    integrated["Year"] = integrated["Year"].astype(int)
    for measure in MART_MEASURES:
        integrated[measure] = pd.to_numeric(integrated[measure], errors="coerce")
    integrated = integrated.dropna(subset=MART_MEASURES, how="all")
    integrated = integrated[key_columns + ["Country Name"] + MART_MEASURES].sort_values(
        ["Country Code", "Year"]
    ).reset_index(drop=True)
    if integrated.duplicated(["Country Code", "Year"]).any():
        raise ValueError("Integrated economic dataset contains duplicate country-year keys.")
    if integrated.empty:
        raise ValueError("Integrated economic dataset is empty after joining the uploaded datasets.")

    transformation = {
        "classification_structure": {
            "grain": "one country-year row per observation",
            "features": RAW_FEATURES,
            "target": "target (1 = Positive Growth, 0 = Zero/Negative Growth)",
            "splits": {
                "train": f"year <= {TRAIN_YEAR_MAX}",
                "validation": f"{TRAIN_YEAR_MAX + 1} <= year <= {VALIDATION_YEAR_MAX}",
                "test": f"year >= {VALIDATION_YEAR_MAX + 1}",
            },
            "preprocessing_reuse": "Saved reference preprocessing pipeline (training-only median imputation with missing indicators + StandardScaler) transforms uploaded raw features; no fit is performed during dashboard execution.",
        },
        "association_structure": {
            "grain": "one complete-case country-year transaction",
            "outcome": f"{OUTCOME_NAME}: <=0 Negative/Zero; (0, positive median] Low Positive; > positive median High Positive",
            "indicators": [
                {
                    "name": spec["name"], "column": spec["column"],
                    "discretization": "zero-boundary + positive median" if spec["kind"] == "growth" else "tertiles (linear interpolation)",
                    "categories": spec["categories"],
                }
                for spec in ASSOCIATION_INDICATORS
            ],
            "missing_strategy": "complete-case deletion across five lagged indicators and current-year growth outcome",
        },
        "integration_structure": {
            "common_keys": ["Country Code", "Year"],
            "measures": MART_MEASURES,
            "grain": "one entity-year row",
            "rows": int(len(integrated)),
            "entities": int(integrated["Country Code"].nunique()),
            "years": int(integrated["Year"].nunique()),
            "year_min": int(integrated["Year"].min()),
            "year_max": int(integrated["Year"].max()),
            "all_null_measure_rows_dropped": True,
            "missing_preserved_as_null": True,
            "lag_cross_checks": cross_checks,
        },
    }

    # Stage 4: Data Mining
    classification = _make_classification_stage(cleaned)
    association = _make_association_stage(cleaned)

    results = {
        "execution_id": execution_id,
        "started_at": started_at,
        "completed_at": utc_now_iso(),
        "validation": validation,
        "content_manifest": validation["content_manifest"],
        "selection": selection,
        "preparation": {
            "cleaned_historical": cleaned,
            "inflation_raw": inflation_raw,
            "credit_raw": credit_raw,
            "inflation_long": inflation_long,
            "credit_long": credit_long,
            "quality": prep_hist["quality"],
            "inflation_quality": inflation_quality,
            "credit_quality": credit_quality,
            "cross_checks": cross_checks,
        },
        "transformation": transformation,
        "integrated": integrated,
        "classification": classification,
        "association": association,
        "pipeline_meta": {
            "model_retrained": False,
            "saved_model_reuse_only": True,
            "apriori_executed_on_uploaded_data": True,
            "saved_reference_rules_loaded": False,
            "reference_association_artifacts_modified": False,
            "reference_classification_artifacts_modified": False,
        },
    }
    results["interpretation"] = _build_interpretation(results)
    # Warehouse and mart are atomically written only after all stages succeed.
    results["databases"] = _persist_databases(results, db_dir)
    results["verification"] = {
        "classification_no_retraining": bool(classification["info"]["model_retrained"] is False),
        "saved_feature_schema_verified": bool(classification["info"]["feature_schema_verified"]),
        "apriori_executed_fresh": bool(association["report"]["verification"]["executed_on_uploaded_data"]),
        "association_metrics_verified": bool(association["report"]["verification"]["n_observations_exact_match"]),
        "warehouse_fact_rows": results["databases"]["validation"]["warehouse"].get("fact_rows"),
        "mart_fact_rows": results["databases"]["validation"]["mart"].get("fact_rows"),
        "warehouse_orphan_keys": (
            results["databases"]["validation"]["warehouse"].get("orphan_country_keys", 0)
            + results["databases"]["validation"]["warehouse"].get("orphan_year_keys", 0)
        ),
        "mart_foreign_key_violations": results["databases"]["validation"]["mart"].get("foreign_key_violations"),
        "integrated_rows": int(len(integrated)),
    }
    results["artifacts_dir"] = persist_execution_artifacts(results, artifact_dir)
    return results


def reference_files() -> dict:
    """Resolve the three official reference upload files in data/reference."""
    candidates = {
        "historical": REFERENCE_DIR / "historical_economic_growth_kdd_dataset.csv",
        "inflation": REFERENCE_DIR / "world_bank_inflation_FP.CPI.TOTL.ZG.csv",
        "private_sector_credit": REFERENCE_DIR / "world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv",
    }
    missing = [str(path) for path in candidates.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing reference dataset file(s): " + ", ".join(missing))
    return candidates


def load_reference_payloads() -> list[tuple[str, bytes]]:
    paths = reference_files()
    return [(path.name, path.read_bytes()) for path in paths.values()]
