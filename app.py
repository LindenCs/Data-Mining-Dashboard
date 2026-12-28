import streamlit as st
import pandas as pd
import numpy as np
import csv
import io
import re
import os
import sqlite3
import json
import html
import sys
from pathlib import Path
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

YEAR_START = 2019
YEAR_END = 2025
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from scripts import kdd_engine as kdd

DATABASE_DIR = Path(os.environ.get("KDD_DATABASE_DIR", str(BASE_DIR / "database")))

CLASSIFICATION_DIR = BASE_DIR / "models" / "growth_classification"
ASSOCIATION_DIR = BASE_DIR / "models" / "association_rules"

st.set_page_config(
    page_title="Economic Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --bg: #F5F4FA;
        --surface: #FFFFFF;
        --surface-soft: #F9F8FD;
        --ink: #231F3D;
        --muted: #64607A;
        --border: #E1DDF0;
        --primary: #5B3FA3;
        --primary-dark: #46307F;
        --navy: #231F3D;
        --amber: #B45309;
        --red: #B42318;
        --blue: #2563EB;
    }
    html, body, [class*="css"] {
        font-family: "Segoe UI", "Inter", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp { background: var(--bg); color: var(--ink); }
    .block-container {
        max-width: 1480px;
        padding-top: 1.65rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3, h4 { color: var(--navy); font-weight: 650; letter-spacing: -0.02em; }
    h1 { font-size: 2rem; }
    h2 { font-size: 1.45rem; margin-top: 1.7rem; }
    h3 { font-size: 1.18rem; margin-top: 1.3rem; }
    p, li { line-height: 1.58; }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
    [data-testid="stSidebar"] label { color: #4A4563; font-size: 0.92rem; }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        padding: 16px 18px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(35, 31, 61, 0.07);
        min-height: 118px;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.055em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: var(--navy);
        font-size: 1.62rem;
        font-weight: 700;
    }
    [data-testid="stMetricDelta"] { font-size: 0.78rem; }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
        background: var(--surface);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        min-height: 40px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] {
        background: var(--primary);
        border-color: var(--primary);
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover {
        background: var(--primary-dark);
        border-color: var(--primary-dark);
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
        color: var(--muted);
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--primary);
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        background: var(--surface);
    }
    div[data-testid="stExpander"] summary { font-weight: 600; color: var(--navy); }
    div[data-testid="stAlert"] { border-radius: 10px; }
    div[data-testid="stFileUploader"] {
        background: var(--surface);
        border-radius: 12px;
        padding: 10px 12px;
        border: 1px solid var(--border);
    }
    hr { border-color: var(--border); }

    /* Application-owned presentation classes */
    .hero {
        background: linear-gradient(118deg, #1B1633 0%, #342657 60%, #5B3FA3 100%);
        border-radius: 16px;
        padding: 28px 32px 30px 32px;
        margin-bottom: 22px;
        box-shadow: 0 4px 18px rgba(35, 31, 61, 0.18);
    }
    .hero .eyebrow {
        color: #D6C9F5;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero h1 {
        color: #FFFFFF;
        font-size: 1.95rem;
        line-height: 1.2;
        margin: 0 0 9px 0;
    }
    .hero p {
        color: #DDD7EE;
        font-size: 0.98rem;
        margin: 0;
        max-width: 920px;
    }
    .brand-box {
        background: linear-gradient(135deg, #231F3D 0%, #3A2B66 100%);
        border-radius: 12px;
        padding: 16px 16px 15px 16px;
        margin-bottom: 18px;
        color: #FFFFFF;
    }
    .brand-box .brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 34px;
        height: 34px;
        border-radius: 8px;
        background: #5B3FA3;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.88rem;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .brand-box .brand-title { font-weight: 700; font-size: 1rem; color: #FFFFFF; line-height: 1.25; }
    .brand-box .brand-subtitle { color: #C9C2E0; font-size: 0.76rem; margin-top: 3px; }
    .nav-kicker {
        color: #8B86A3;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 2px 0 4px 0;
    }
    .sidebar-status {
        border: 1px solid var(--border);
        background: var(--surface-soft);
        border-radius: 10px;
        padding: 12px 13px;
        margin-top: 8px;
    }
    .status-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        padding: 5px 0;
        font-size: 0.78rem;
        color: #5A5570;
    }
    .status-row strong { color: #231F3D; font-weight: 600; }
    .pill {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }
    .pill.ok { background: #ECE7FA; color: #46307F; }
    .pill.warn { background: #FDF1DE; color: #92400E; }
    .pill.neutral { background: #EFEDF7; color: #5A5570; }
    .pill.danger { background: #FDECEA; color: #B42318; }
    .callout {
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 4px solid var(--primary);
        border-radius: 10px;
        padding: 14px 16px;
        margin: 10px 0 14px 0;
    }
    .callout.warning { border-left-color: var(--amber); }
    .callout.danger { border-left-color: var(--red); }
    .callout .callout-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: var(--navy);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 5px;
    }
    .callout .callout-body { color: #4A4563; font-size: 0.92rem; line-height: 1.55; }
    .surface-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(35, 31, 61, 0.05);
    }
    .surface-card h4 {
        margin: 0 0 8px 0;
        font-size: 0.98rem;
        color: var(--navy);
    }
    .surface-card ul { margin: 0; padding-left: 18px; color: #4A4563; font-size: 0.9rem; }
    .surface-card li { margin-bottom: 6px; }
    .surface-card p { color: #4A4563; font-size: 0.9rem; margin-bottom: 0; }
    .metric-def-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 15px 16px;
        height: 100%;
    }
    .metric-def-card .metric-name {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--primary);
        margin-bottom: 5px;
    }
    .metric-def-card .metric-formula {
        font-family: Consolas, "SFMono-Regular", Menlo, monospace;
        font-size: 0.78rem;
        color: #4A4563;
        background: #F1EEF9;
        padding: 5px 7px;
        border-radius: 5px;
        margin-bottom: 7px;
    }
    .metric-def-card p { color: #5A5570; font-size: 0.84rem; margin: 0; }
    .workflow-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 17px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(35, 31, 61, 0.05);
    }
    .workflow-card .step { color: #8B86A3; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; }
    .workflow-card h4 { margin: 5px 0 5px 0; font-size: 0.97rem; }
    .workflow-card p { color: #5A5570; font-size: 0.82rem; margin: 0 0 9px 0; }
    .section-note { color: var(--muted); font-size: 0.9rem; margin-top: -4px; margin-bottom: 12px; }
    .table-caption { color: var(--muted); font-size: 0.82rem; margin-top: 4px; margin-bottom: 12px; }
    .tag {
        display: inline-block;
        background: #EFEDF7;
        color: #4A4563;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0 4px 4px 0;
    }
    @media (max-width: 900px) {
        .block-container { padding-left: 1.1rem; padding-right: 1.1rem; }
        .hero { padding: 22px 20px 24px 20px; border-radius: 12px; }
        .hero h1 { font-size: 1.55rem; line-height: 1.22; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 calc(50% - 0.5rem) !important;
            width: auto !important;
            min-width: 0 !important;
        }
        [data-testid="stMetric"] { min-height: 0; padding: 13px 14px; }
        [data-testid="stMetricValue"] { font-size: 1.38rem; }
    }
    @media (max-width: 600px) {
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex-basis: 100% !important;
        }
        .metric-def-card, .workflow-card, .surface-card { height: auto; }
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATASET READING AND HELPERS
# ============================================================

def read_dataset(file):
    content = file.getvalue()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")

    header_row = None
    for index, row in enumerate(csv.reader(io.StringIO(text))):
        normalized = [str(value).strip() for value in row]
        if "Country Name" in normalized and "Country Code" in normalized:
            header_row = index
            break

    if header_row is None:
        frame = pd.read_csv(io.BytesIO(content), na_values=["..", ""])
    else:
        frame = pd.read_csv(
            io.BytesIO(content), skiprows=header_row,
            na_values=["..", ""], keep_default_na=True
        )

    frame.columns = [str(column).strip() for column in frame.columns]
    empty_unnamed = [
        column for column in frame.columns
        if re.fullmatch(r"Unnamed:\s*\d+", column) and frame[column].isna().all()
    ]
    if empty_unnamed:
        frame = frame.drop(columns=empty_unnamed)
    for column in get_year_columns(frame, all_years=True):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def get_year_columns(df, all_years=False):
    years = [
        str(column).strip() for column in df.columns
        if re.fullmatch(r"\d{4}", str(column).strip())
    ]
    if all_years:
        return years
    return [year for year in years if YEAR_START <= int(year) <= YEAR_END]


INDICATOR_CODE_NAMES = {
    "NY.GDP.MKTP.KD.ZG": "GDP Growth",
    "FP.CPI.TOTL.ZG": "Inflation",
    "FS.AST.PRVT.GD.ZS": "Private Sector Credit",
}


def indicator_name(filename, df):
    if "Indicator Code" in df.columns:
        codes = df["Indicator Code"].dropna().astype(str).str.strip().unique()
        for code in codes:
            if code in INDICATOR_CODE_NAMES:
                return INDICATOR_CODE_NAMES[code]

    name = filename.lower()
    if "gdp" in name:
        return "GDP Growth"
    if "inflation" in name:
        return "Inflation"
    if "credit" in name:
        return "Private Sector Credit"

    if "Indicator Name" in df.columns:
        joined_names = " ".join(
            df["Indicator Name"].dropna().astype(str).str.lower().unique()
        )
        if "gdp growth" in joined_names:
            return "GDP Growth"
        if "inflation" in joined_names:
            return "Inflation"
        if "credit to private sector" in joined_names:
            return "Private Sector Credit"
        values = df["Indicator Name"].dropna()
        if not values.empty:
            return str(values.iloc[0])
    return os.path.splitext(os.path.basename(filename))[0].replace("_", " ").title()

# ============================================================
# MISSING-VALUE TREATMENT
# Only the actual indicator year columns are treated.
# Metadata fields are measured separately and never imputed.
# ============================================================

def clean_missing_values(df, columns, method):
    result = df.copy()
    columns = [column for column in columns if column in result.columns]
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    before = int(result[columns].isna().sum().sum()) if columns else 0
    rows_before = len(result)
    missing_any = result[columns].isna().any(axis=1) if columns else pd.Series(False, index=result.index)
    all_missing_mask = result[columns].isna().all(axis=1) if columns else pd.Series(False, index=result.index)
    rows_with_missing_before = int(missing_any.sum())
    all_missing_rows = int(all_missing_mask.sum())
    skipped = []
    fill_values = {}
    cells_imputed = 0
    rows_imputed = 0

    if method == "Remove Rows":
        result = result.loc[~missing_any].copy() if columns else result
    else:
        eligible = ~all_missing_mask
        rows_to_impute = eligible & missing_any
        rows_imputed = int(rows_to_impute.sum())
        for column in columns:
            if not result[column].isna().any():
                continue
            if method == "Mean":
                fill_value = result[column].mean()
            elif method == "Median":
                fill_value = result[column].median()
            else:
                modes = result[column].mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else np.nan

            if pd.notna(fill_value):
                target_mask = eligible & result[column].isna()
                cells_imputed += int(target_mask.sum())
                result.loc[target_mask, column] = fill_value
                fill_values[column] = float(fill_value)
            else:
                skipped.append(column)

    after = int(result[columns].isna().sum().sum()) if columns else 0
    rows_with_missing_after = int(result[columns].isna().any(axis=1).sum()) if columns else 0
    rows_all_missing_left = int(result[columns].isna().all(axis=1).sum()) if columns else 0
    rows_removed = rows_before - len(result)
    cells_removed_with_rows = (before - after) if method == "Remove Rows" else 0

    return result, {
        "indicator_missing_before": before,
        "indicator_missing_after": after,
        "indicator_missing_filled": cells_imputed,
        "indicator_missing_removed_with_rows": cells_removed_with_rows,
        "rows_with_missing_before": rows_with_missing_before,
        "rows_with_missing_after": rows_with_missing_after,
        "rows_all_missing_before": all_missing_rows,
        "rows_all_missing_left": rows_all_missing_left,
        "rows_imputed": rows_imputed,
        "rows_before": rows_before,
        "rows_after": len(result),
        "rows_removed": rows_removed,
        "skipped_columns": skipped,
        "fill_values": fill_values,
    }

# ============================================================
# OUTLIER DETECTION
# ============================================================

def clean_outliers(df, columns, method, action, threshold):
    result = df.copy()
    masks = {}
    limits = {}

    for column in columns:
        values = pd.to_numeric(result[column], errors="coerce")
        valid = values.dropna()
        if len(valid) < 4 or valid.nunique() < 2:
            continue

        if method == "IQR":
            q1, q3 = valid.quantile([0.25, 0.75])
            spread = q3 - q1
            lower = q1 - 1.5 * spread
            upper = q3 + 1.5 * spread
        else:
            mean = valid.mean()
            std = valid.std(ddof=0)
            if not np.isfinite(std) or std == 0:
                continue
            lower = mean - threshold * std
            upper = mean + threshold * std

        mask = ((values < lower) | (values > upper)).fillna(False)
        if mask.any():
            masks[column] = mask
            limits[column] = (lower, upper)

    if not masks:
        return result, {
            "outlier_cells": 0,
            "outlier_cells_treated": 0,
            "unique_rows_with_outliers": 0,
            "rows_removed": 0,
            "by_column": {}
        }

    by_column = {column: int(mask.sum()) for column, mask in masks.items()}
    outlier_cells = int(sum(by_column.values()))
    combined_mask = pd.DataFrame(masks).any(axis=1)
    unique_rows = int(combined_mask.sum())
    rows_removed = 0

    if action == "Remove Rows":
        rows_removed = unique_rows
        result = result.loc[~combined_mask].copy()
    else:
        for column, (lower, upper) in limits.items():
            result[column] = pd.to_numeric(result[column], errors="coerce").clip(lower, upper)

    return result, {
        "outlier_cells": outlier_cells,
        "outlier_cells_treated": outlier_cells if action != "Remove Rows" else 0,
        "unique_rows_with_outliers": unique_rows,
        "rows_removed": rows_removed,
        "by_column": by_column
    }

# ============================================================
# DATA INTEGRATION
# Only 2019-2025 is used, and only real country-year keys
# with at least one observed indicator are kept.
# ============================================================

def convert_to_long(df, filename):
    required = {"Country Name", "Country Code"}
    years = get_year_columns(df)
    if not required.issubset(df.columns) or not years:
        return None

    indicator = indicator_name(filename, df)
    selected = df[["Country Name", "Country Code"] + years].copy()
    selected["Country Name"] = selected["Country Name"].astype("string").str.strip()
    selected["Country Code"] = selected["Country Code"].astype("string").str.strip()
    selected = selected.dropna(subset=["Country Name", "Country Code"])
    selected = selected[
        (selected["Country Name"] != "") & (selected["Country Code"] != "")
    ]

    long_frame = selected.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=years,
        var_name="Year",
        value_name=indicator
    )
    long_frame["Year"] = pd.to_numeric(long_frame["Year"], errors="coerce")
    long_frame[indicator] = pd.to_numeric(long_frame[indicator], errors="coerce")
    long_frame = long_frame.dropna(subset=["Year"])
    long_frame["Year"] = long_frame["Year"].astype(int)

    # Collapse any repeated country-year keys before merging, avoiding
    # many-to-many joins that inflate the integrated record count.
    long_frame = long_frame.groupby(
        ["Country Code", "Year"], as_index=False
    ).agg({"Country Name": "first", indicator: "mean"})
    return long_frame


def build_integrated_data(datasets):
    frames = []
    for filename, frame in datasets.items():
        converted = convert_to_long(frame, filename)
        if converted is None:
            return None, "A dataset is missing Country Name, Country Code, or 2019-2025 year columns."
        frames.append(converted)

    if len(frames) != 3:
        return None, "Exactly three compatible datasets are required."

    indicator_columns = []
    country_lookup_parts = []
    keyed_frames = []
    for frame in frames:
        indicator_columns.extend(
            [column for column in frame.columns if column not in ["Country Name", "Country Code", "Year"]]
        )
        country_lookup_parts.append(frame[["Country Code", "Country Name"]])
        keyed_frames.append(frame.drop(columns=["Country Name"]))

    if len(set(indicator_columns)) != 3:
        return None, "The three uploaded files must represent three different indicators. Check their filenames."

    integrated = keyed_frames[0]
    for frame in keyed_frames[1:]:
        integrated = integrated.merge(
            frame, on=["Country Code", "Year"], how="outer", validate="one_to_one"
        )

    country_lookup = pd.concat(country_lookup_parts, ignore_index=True)
    country_lookup = country_lookup.dropna(subset=["Country Code", "Country Name"])
    country_lookup = country_lookup.drop_duplicates(subset=["Country Code"], keep="first")
    integrated = integrated.merge(country_lookup, on="Country Code", how="left", validate="many_to_one")

    # Do not count empty country-year combinations as fact records.
    integrated = integrated.dropna(subset=indicator_columns, how="all")
    integrated = integrated[["Country Name", "Country Code", "Year"] + indicator_columns]
    integrated = integrated.sort_values(["Country Name", "Year"]).reset_index(drop=True)
    return integrated, None

# ============================================================
# LEAKAGE REVIEW AND CLASS BALANCING
# ============================================================

def find_suspicious_features(columns, target):
    keywords = ["future", "next", "after", "outcome", "result", "target", "label", "leak"]
    return [column for column in columns if column != target and any(word in str(column).lower() for word in keywords)]


def balance_classes(df, target, method):
    data = df.dropna(subset=[target]).copy()
    counts = data[target].value_counts()
    if len(counts) < 2:
        return None

    rng_seed = 42
    parts = []
    if method == "Oversampling":
        target_size = int(counts.max())
        for label, group in data.groupby(target):
            if len(group) < target_size:
                group = pd.concat([
                    group,
                    group.sample(n=target_size - len(group), replace=True, random_state=rng_seed)
                ])
            parts.append(group)
    else:
        target_size = int(counts.min())
        for _, group in data.groupby(target):
            parts.append(group.sample(n=target_size, replace=False, random_state=rng_seed))

    return pd.concat(parts).sample(frac=1, random_state=rng_seed).reset_index(drop=True)

# ============================================================
# SQLITE DATA WAREHOUSE
# ============================================================

def warehouse_file_path():
    os.makedirs("database", exist_ok=True)
    return os.path.abspath(os.path.join("database", "business_warehouse.db"))


def reset_warehouse():
    path = warehouse_file_path()
    if not os.path.exists(path):
        return
    connection = sqlite3.connect(path)
    try:
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
            connection
        )["name"].tolist()
        for table in tables:
            connection.execute(f'DELETE FROM "{table}"')
        connection.commit()
    finally:
        connection.close()


def save_warehouse(datasets, integrated, raw_datasets=None):
    path = warehouse_file_path()
    temp_path = path + ".tmp"
    if os.path.exists(temp_path):
        os.remove(temp_path)
    connection = None
    try:
        connection = sqlite3.connect(temp_path)
        for filename, frame in datasets.items():
            table = re.sub(r"\W+", "_", os.path.splitext(filename)[0].lower()).strip("_")
            frame.to_sql("staging_" + table, connection, if_exists="replace", index=False)

        source_parts = []
        for frame in (raw_datasets or datasets).values():
            if {"Country Code", "Country Name"}.issubset(frame.columns):
                part = frame[["Country Code", "Country Name"]].copy()
                part["Country Code"] = part["Country Code"].astype("string").str.strip()
                part["Country Name"] = part["Country Name"].astype("string").str.strip()
                source_parts.append(part)
        if source_parts:
            dim_country = pd.concat(source_parts, ignore_index=True)
            dim_country = dim_country.dropna(subset=["Country Code", "Country Name"])
            dim_country = dim_country.drop_duplicates(subset=["Country Code"], keep="first")
            dim_country = dim_country.sort_values("Country Code")
        else:
            dim_country = integrated[["Country Code", "Country Name"]].drop_duplicates()
        dim_year = integrated[["Year"]].drop_duplicates().sort_values("Year")
        dim_country.to_sql("dim_country", connection, if_exists="replace", index=False)
        dim_year.to_sql("dim_year", connection, if_exists="replace", index=False)
        fact = integrated.drop(columns=["Country Name"])
        fact.to_sql("fact_economic_indicators", connection, if_exists="replace", index=False)
        connection.commit()
        connection.close()
        connection = None
        os.replace(temp_path, path)
    finally:
        if connection is not None:
            connection.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return path


# ============================================================
# ECONOMIC ANALYSIS DATA MART
# Separate SQLite schema because SQLite identifiers are
# case-insensitive and the warehouse tables must remain intact.
# ============================================================

MART_MEASURES = ["GDP Growth", "Inflation", "Private Sector Credit"]
MART_DB_FILENAME = "economic_analysis_mart.db"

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


def mart_file_path():
    os.makedirs("database", exist_ok=True)
    return os.path.abspath(os.path.join("database", MART_DB_FILENAME))


def create_mart_schema(connection):
    connection.execute("PRAGMA foreign_keys = ON")
    for statement in MART_SCHEMA_SQL:
        connection.execute(statement)


def load_world_bank_metadata():
    paths = []
    for root in ["data"]:
        if not os.path.exists(root):
            continue
        for directory, _, filenames in os.walk(root):
            for filename in filenames:
                if re.match(r"Metadata_Country.*\.csv$", filename, flags=re.IGNORECASE):
                    paths.append(os.path.join(directory, filename))
    paths = sorted(set(paths))
    frames = []
    for path in paths:
        try:
            meta = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        meta.columns = [str(column).strip() for column in meta.columns]
        if not {"Country Code", "Region", "IncomeGroup"}.issubset(meta.columns):
            continue
        part = meta[["Country Code", "Region", "IncomeGroup", "TableName"]].copy()
        part["Country Code"] = part["Country Code"].astype("string").str.strip()
        part = part.dropna(subset=["Country Code"])
        part = part[part["Country Code"] != ""]
        frames.append(part)
    if not frames:
        return {}, []
    combined = pd.concat(frames, ignore_index=True)
    for column in ["Region", "IncomeGroup", "TableName"]:
        combined[column] = combined[column].astype("string").str.strip()
        combined.loc[combined[column] == "", column] = pd.NA
    combined = combined.drop_duplicates()
    conflicts = combined.groupby("Country Code").filter(lambda group: len(group) > 1)
    if not conflicts.empty:
        raise ValueError(
            "World Bank metadata files disagree for: "
            + ", ".join(sorted(conflicts["Country Code"].astype(str).unique()))
        )
    records = {}
    for _, row in combined.iterrows():
        records[str(row["Country Code"])] = {
            "Region": None if pd.isna(row["Region"]) else str(row["Region"]),
            "Income_Group": None if pd.isna(row["IncomeGroup"]) else str(row["IncomeGroup"]),
            "TableName": None if pd.isna(row["TableName"]) else str(row["TableName"]),
        }
    return records, paths


def classify_entities(integrated, metadata):
    if not metadata:
        raise ValueError(
            "Reliable World Bank Metadata_Country CSV files were not found under data/. "
            "Cannot classify countries and aggregates safely."
        )
    entities = integrated[["Country Code", "Country Name"]].copy()
    entities["Country Code"] = entities["Country Code"].astype(str).str.strip()
    entities["Country Name"] = entities["Country Name"].astype(str).str.strip()
    entities = entities.dropna(subset=["Country Code", "Country Name"])
    entities = entities.drop_duplicates(subset=["Country Code"], keep="first")
    rows = []
    missing_metadata = []
    for _, row in entities.iterrows():
        code = row["Country Code"]
        info = metadata.get(code)
        if info is None:
            missing_metadata.append(code)
            rows.append({
                "Country_Code": code,
                "Country_Name": row["Country Name"],
                "Region": None,
                "Income_Group": None,
                "Entity_Type": "Unknown",
            })
            continue
        region = info["Region"]
        income_group = info["Income_Group"]
        entity_type = "Country" if region is not None and income_group is not None else "Aggregate"
        rows.append({
            "Country_Code": code,
            "Country_Name": row["Country Name"],
            "Region": region,
            "Income_Group": income_group,
            "Entity_Type": entity_type,
        })
    if missing_metadata:
        raise ValueError(
            "No World Bank metadata entry for integrated entity code(s): "
            + ", ".join(sorted(missing_metadata))
        )
    return pd.DataFrame(rows).sort_values("Country_Code").reset_index(drop=True)


def sql_value(value):
    return None if pd.isna(value) else float(value)


def reset_data_mart():
    path = mart_file_path()
    if not os.path.exists(path):
        return
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        existing = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for table in ["Fact_Economic_Indicators", "Dim_Country", "Dim_Year"]:
            if table in existing:
                connection.execute(f'DELETE FROM "{table}"')
        connection.commit()
    finally:
        connection.close()


def save_data_mart(integrated, metadata):
    required = ["Country Code", "Year"] + MART_MEASURES
    missing_columns = [column for column in required if column not in integrated.columns]
    if missing_columns:
        raise ValueError("Integrated data is missing required columns: " + ", ".join(missing_columns))
    if integrated.duplicated(subset=["Country Code", "Year"]).any():
        raise ValueError("Integrated data contains duplicate country-year keys; data mart was not built.")

    dim_country = classify_entities(integrated, metadata)
    dim_year = (
        integrated[["Year"]].dropna().drop_duplicates()
        .sort_values("Year")
    )
    dim_year["Year"] = dim_year["Year"].astype(int)

    fact = integrated[["Country Code", "Year"] + MART_MEASURES].copy()
    fact["Country Code"] = fact["Country Code"].astype(str).str.strip()
    fact["Year"] = fact["Year"].astype(int)
    if fact.duplicated(subset=["Country Code", "Year"]).any():
        raise ValueError("Fact records contain duplicate country-year keys.")
    invalid_codes = set(fact["Country Code"]) - set(dim_country["Country_Code"])
    invalid_years = set(fact["Year"]) - set(dim_year["Year"])
    if invalid_codes or invalid_years:
        raise ValueError("Fact records have keys missing from dimensions.")

    path = mart_file_path()
    temp_path = path + ".tmp"
    if os.path.exists(temp_path):
        os.remove(temp_path)
    connection = None
    try:
        connection = sqlite3.connect(temp_path)
        create_mart_schema(connection)
        connection.executemany(
            "INSERT INTO Dim_Country (Country_Code, Country_Name, Region, Income_Group, Entity_Type) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (
                    row["Country_Code"], row["Country_Name"], row["Region"],
                    row["Income_Group"], row["Entity_Type"]
                )
                for _, row in dim_country.iterrows()
            ],
        )
        connection.executemany(
            "INSERT INTO Dim_Year (Year) VALUES (?)",
            [(int(year),) for year in dim_year["Year"].tolist()],
        )
        connection.executemany(
            "INSERT INTO Fact_Economic_Indicators "
            "(Country_Code, Year, GDP_Growth, Inflation, Private_Sector_Credit) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (
                    row["Country Code"], int(row["Year"]),
                    sql_value(row["GDP Growth"]),
                    sql_value(row["Inflation"]),
                    sql_value(row["Private Sector Credit"]),
                )
                for _, row in fact.iterrows()
            ],
        )
        connection.commit()
        connection.close()
        connection = None
        os.replace(temp_path, path)
    finally:
        if connection is not None:
            connection.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return path


MART_ANALYTICAL_QUERIES = {
    "Average indicators by year (countries only)": """
        SELECT Year,
               COUNT(*) AS Records,
               COUNT(GDP_Growth) AS GDP_Growth_Non_Null,
               ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth,
               COUNT(Inflation) AS Inflation_Non_Null,
               ROUND(AVG(Inflation), 3) AS Avg_Inflation,
               COUNT(Private_Sector_Credit) AS Credit_Non_Null,
               ROUND(AVG(Private_Sector_Credit), 3) AS Avg_Private_Credit
        FROM VW_Country_Economic_Indicators
        GROUP BY Year
        ORDER BY Year
    """,
    "Top 10 countries by average GDP growth (full period)": """
        SELECT Country_Code, Country_Name,
               COUNT(GDP_Growth) AS Years_With_GDP_Growth,
               ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth
        FROM VW_Country_Economic_Indicators
        GROUP BY Country_Code, Country_Name
        HAVING COUNT(GDP_Growth) > 0
        ORDER BY Avg_GDP_Growth DESC
        LIMIT 10
    """,
    "Highest inflation in latest year (countries only)": """
        SELECT Country_Code, Country_Name, Year,
               ROUND(Inflation, 3) AS Inflation,
               ROUND(GDP_Growth, 3) AS GDP_Growth,
               ROUND(Private_Sector_Credit, 3) AS Private_Sector_Credit
        FROM VW_Country_Economic_Indicators
        WHERE Year = (SELECT MAX(Year) FROM Dim_Year)
          AND Inflation IS NOT NULL
        ORDER BY Inflation DESC
        LIMIT 10
    """,
    "Average indicators by income group (countries only)": """
        SELECT Income_Group,
               COUNT(DISTINCT Country_Code) AS Countries,
               COUNT(Inflation) AS Inflation_Observations,
               ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth,
               ROUND(AVG(Inflation), 3) AS Avg_Inflation,
               ROUND(AVG(Private_Sector_Credit), 3) AS Avg_Private_Credit
        FROM VW_Country_Economic_Indicators
        GROUP BY Income_Group
        ORDER BY Income_Group
    """,
    "Regional / economic aggregates in latest year": """
        SELECT Country_Code, Country_Name, Year,
               ROUND(GDP_Growth, 3) AS GDP_Growth,
               ROUND(Inflation, 3) AS Inflation,
               ROUND(Private_Sector_Credit, 3) AS Private_Sector_Credit
        FROM VW_Regional_Economic_Indicators
        WHERE Year = (SELECT MAX(Year) FROM Dim_Year)
        ORDER BY Country_Name
    """,
}


# ============================================================
# SAVED ARTIFACT LOADING AND PRESENTATION HELPERS
# ============================================================

PAGES = [
    "Executive Overview",
    "Data Preparation",
    "Uploaded Data KDD",
    "Warehouse & Data Mart",
    "Classification",
    "Association Rules",
    "Interpretation & Evaluation",
]

MODEL_LABELS = {
    "baseline_majority": "Majority baseline",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

SPLIT_LABELS = {
    "train": "Training",
    "validation": "Validation",
    "test": "Test",
}

OUTCOME_LABELS = {
    "Negative/Zero": "Negative/Zero Growth",
    "Low Positive": "Low Positive Growth",
    "High Positive": "High Positive Growth",
}

OUTCOME_COLORS = {
    "Negative/Zero Growth": "#B42318",
    "Low Positive Growth": "#B45309",
    "High Positive Growth": "#5B3FA3",
}

FEATURE_LABELS = {
    "growth_lag1_pct": "Prior GDP Growth",
    "inflation_lag1_pct": "Prior Inflation",
    "credit_lag1_pct_gdp": "Prior Private Credit",
    "unemployment_lag1_pct": "Prior Unemployment",
    "exports_lag1_pct_gdp": "Prior Exports",
    "real_interest_lag1_pct": "Prior Real Interest Rate",
    "log_gdp_per_capita_lag1": "Prior Log GDP per Capita",
    "population_growth_lag1_pct": "Prior Population Growth",
}


def outcome_label(raw_value):
    text = str(raw_value)
    if "=" in text:
        text = text.split("=")[-1]
    return OUTCOME_LABELS.get(text, text)


def display_feature_name(feature):
    feature = str(feature)
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature.startswith("missingindicator_"):
        base = feature[len("missingindicator_"):]
        return "Missing flag: " + FEATURE_LABELS.get(base, base.replace("_", " ").title())
    if feature == "missingindicator":
        return "Missing-value indicator"
    return feature.replace("_", " ").title()


def load_csv_artifact(path):
    try:
        if not path.exists():
            return None, f"Missing file: {path}"
        return pd.read_csv(path), None
    except Exception as error:
        return None, f"{path}: {error}"


def load_json_artifact(path):
    try:
        if not path.exists():
            return None, f"Missing file: {path}"
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as error:
        return None, f"{path}: {error}"


def load_text_artifact(path):
    try:
        if not path.exists():
            return None, f"Missing file: {path}"
        return path.read_text(encoding="utf-8"), None
    except Exception as error:
        return None, f"{path}: {error}"


def load_classification_artifacts():
    data = {}
    errors = []
    specs = [
        ("metrics", "metrics_comparison.csv", "csv"),
        ("evaluation", "evaluation_results.json", "json"),
        ("fi_decision_tree", "feature_importance_decision_tree.csv", "csv"),
        ("fi_random_forest", "feature_importance_random_forest.csv", "csv"),
        ("config", "model_config.json", "json"),
        ("feature_metadata", "feature_metadata.json", "json"),
        ("report_md", "MODEL_EVALUATION_REPORT.md", "text"),
    ]
    for key, filename, kind in specs:
        path = CLASSIFICATION_DIR / filename
        if kind == "csv":
            value, error = load_csv_artifact(path)
        elif kind == "json":
            value, error = load_json_artifact(path)
        else:
            value, error = load_text_artifact(path)
        data[key] = value
        if error:
            errors.append(error)
    return data, errors


def load_association_artifacts():
    data = {}
    errors = []
    specs = [
        ("rules", "filtered_ranked_rules.csv", "csv"),
        ("dominance", "rule_dominance_analysis.csv", "csv"),
        ("sensitivity", "threshold_sensitivity.csv", "csv"),
        ("report", "association_rules_report.json", "json"),
        ("disc", "discretization_config.json", "json"),
        ("config", "apriori_config.json", "json"),
        ("missingness", "missingness_audit.csv", "csv"),
        ("frequent_itemsets", "frequent_itemsets.csv", "csv"),
        ("report_md", "ASSOCIATION_RULES_REPORT.md", "text"),
    ]
    for key, filename, kind in specs:
        path = ASSOCIATION_DIR / filename
        if kind == "csv":
            value, error = load_csv_artifact(path)
        elif kind == "json":
            value, error = load_json_artifact(path)
        else:
            value, error = load_text_artifact(path)
        data[key] = value
        if error:
            errors.append(error)
    return data, errors


def nested_get(data, keys, default=None):
    current = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def artifact_status():
    classification_ready = (
        (CLASSIFICATION_DIR / "evaluation_results.json").exists()
        and (CLASSIFICATION_DIR / "metrics_comparison.csv").exists()
    )
    association_ready = (
        (ASSOCIATION_DIR / "filtered_ranked_rules.csv").exists()
        and (ASSOCIATION_DIR / "association_rules_report.json").exists()
    )
    return classification_ready, association_ready


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_callout(title, body, tone="teal"):
    st.markdown(
        f"""
        <div class="callout {html.escape(tone)}">
            <div class="callout-title">{html.escape(title)}</div>
            <div class="callout-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def summary_card(title, items, intro=None):
    parts = []
    if intro:
        parts.append(f"<p>{html.escape(intro)}</p>")
    if items:
        list_items = "".join(f"<li>{html.escape(str(item))}</li>" for item in items)
        parts.append(f"<ul>{list_items}</ul>")
    st.markdown(
        f'<div class="surface-card"><h4>{html.escape(title)}</h4>{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def workflow_card(step, title, description, status, tone):
    st.markdown(
        f"""
        <div class="workflow-card">
            <div class="step">{html.escape(step)}</div>
            <h4>{html.escape(title)}</h4>
            <p>{html.escape(description)}</p>
            <span class="pill {html.escape(tone)}">{html.escape(status)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_def_card(name, formula, description):
    st.markdown(
        f"""
        <div class="metric-def-card">
            <div class="metric-name">{html.escape(name)}</div>
            <div class="metric-formula">{html.escape(formula)}</div>
            <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_artifacts(section_name, errors, expected_dir):
    st.warning(
        f"{section_name} results are currently unavailable. The dashboard will display them automatically when the saved artifacts are present."
    )
    st.caption(f"Expected artifact directory: `{expected_dir}`")
    if errors:
        with st.expander("Missing or unreadable artifact details", expanded=False):
            for error in errors:
                st.write(f"- {error}")


def fmt4(value):
    if value is None or pd.isna(value):
        return "Unavailable"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def fmt3(value):
    if value is None or pd.isna(value):
        return "Unavailable"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_pct(value, decimals=1):
    if value is None or pd.isna(value):
        return "Unavailable"
    try:
        return f"{float(value) * 100:.{decimals}f}%"
    except (TypeError, ValueError):
        return str(value)


def style_plot(fig, height=360, legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=12, t=52, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Inter, system-ui, sans-serif", color="#4A4563", size=12),
        title=dict(font=dict(size=15, color="#231F3D"), x=0, xanchor="left"),
        hoverlabel=dict(bgcolor="#231F3D", font_color="#FFFFFF", bordercolor="#231F3D"),
        legend=(
            dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            if legend
            else None
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D8D3EB", tickfont=dict(color="#5A5570"))
    fig.update_yaxes(gridcolor="#ECE9F6", zeroline=False, linecolor="#D8D3EB", tickfont=dict(color="#5A5570"))
    return fig


def show_plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def get_eval_block(eval_json, model, split):
    if not isinstance(eval_json, dict):
        return None
    if model == "baseline_majority":
        return nested_get(eval_json, ["baseline_majority", split])
    return nested_get(eval_json, ["models", model, split])


def metrics_row(metrics_df, model, split):
    if metrics_df is None or not {"model", "split"}.issubset(metrics_df.columns):
        return None
    subset = metrics_df[(metrics_df["model"] == model) & (metrics_df["split"] == split)]
    if subset.empty:
        return None
    return subset.iloc[0].to_dict()


def classification_metric(eval_json, metrics_df, model, split, key):
    block = get_eval_block(eval_json, model, split)
    if block:
        if key in block and pd.notna(block[key]):
            return float(block[key])
        nested_map = {
            "zero_negative_precision": ("zero_negative_growth", "precision"),
            "zero_negative_recall": ("zero_negative_growth", "recall"),
            "zero_negative_f1": ("zero_negative_growth", "f1"),
            "positive_precision": ("positive_growth", "precision"),
            "positive_recall": ("positive_growth", "recall"),
            "positive_f1": ("positive_growth", "f1"),
        }
        if key in nested_map:
            value = nested_get(block, nested_map[key])
            if value is not None and pd.notna(value):
                return float(value)
    row = metrics_row(metrics_df, model, split)
    if row and key in row and pd.notna(row[key]):
        return float(row[key])
    return None


def build_comparison_rows(eval_json, metrics_df, splits=("validation", "test")):
    rows = []
    for split in splits:
        for model in ["baseline_majority", "decision_tree", "random_forest"]:
            record = {
                "Model": MODEL_LABELS[model],
                "Split": SPLIT_LABELS[split],
                "Accuracy": classification_metric(eval_json, metrics_df, model, split, "accuracy"),
                "Balanced Accuracy": classification_metric(eval_json, metrics_df, model, split, "balanced_accuracy"),
                "Macro F1": classification_metric(eval_json, metrics_df, model, split, "macro_f1"),
                "Zero/Negative Precision": classification_metric(eval_json, metrics_df, model, split, "zero_negative_precision"),
                "Zero/Negative Recall": classification_metric(eval_json, metrics_df, model, split, "zero_negative_recall"),
                "Zero/Negative F1": classification_metric(eval_json, metrics_df, model, split, "zero_negative_f1"),
            }
            if any(value is not None for value in record.values() if not isinstance(value, str)):
                rows.append(record)
    return pd.DataFrame(rows)


def get_integrated_data():
    if not st.session_state.pipeline_complete:
        return None, None
    return build_integrated_data(st.session_state.processed_datasets)


# ============================================================
# WORKFLOW B HELPERS: UPLOADED-DATA SCHEMA CHECK AND PATTERNS
# ============================================================

UPLOADED_REFERENCE_SOURCE_MAP = {
    "growth_lag1_pct": "GDP Growth",
    "inflation_lag1_pct": "Inflation",
    "credit_lag1_pct_gdp": "Private Sector Credit",
}


def reference_classifier_schema_status(columns):
    metadata, error = load_json_artifact(CLASSIFICATION_DIR / "feature_metadata.json")
    if metadata is None:
        return None, [], [], error or "Feature metadata unavailable."
    required = nested_get(metadata, ["raw_lagged_economic_features"], []) or []
    if not required:
        return None, [], [], "Feature metadata does not list required raw predictors."
    available = {str(column).strip() for column in columns}
    present = [feature for feature in required if feature in available]
    missing = [feature for feature in required if feature not in available]
    return required, present, missing, None


def apply_reference_classifier_readonly(df, required):
    missing = [feature for feature in required if feature not in df.columns]
    if missing:
        return None, "Missing required predictors: " + ", ".join(missing)
    raw = df[required].apply(pd.to_numeric, errors="coerce")
    observed = raw.notna().any(axis=1)
    if not observed.any():
        return None, "No rows contain observed values for the required predictors."
    try:
        import joblib
        pipeline = joblib.load(CLASSIFICATION_DIR / "preprocessing_pipeline_reference.joblib")
        model = joblib.load(CLASSIFICATION_DIR / "decision_tree_best.joblib")
    except Exception as error:
        return None, f"Could not load saved reference artifacts: {error}"
    try:
        transformed = pipeline.transform(raw.loc[observed])
        predicted = model.predict(transformed)
    except Exception as error:
        return None, f"Saved reference pipeline/model could not process this schema: {error}"
    config, _ = load_json_artifact(CLASSIFICATION_DIR / "model_config.json")
    class_labels = nested_get(config or {}, ["class_labels"], {}) or {}
    identifier_columns = [column for column in ["Country Name", "Country Code", "Year"] if column in df.columns]
    result = df.loc[observed, identifier_columns].copy()
    result["Reference Prediction"] = [
        class_labels.get(str(int(value)), class_labels.get(str(value), str(value)))
        for value in predicted
    ]
    return result, None


def uploaded_tertile_categories(series):
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype="object"), None
    low_cut = float(valid.quantile(1 / 3))
    high_cut = float(valid.quantile(2 / 3))

    def label(value):
        if pd.isna(value):
            return np.nan
        if value <= low_cut:
            return "Low"
        if value <= high_cut:
            return "Medium"
        return "High"

    return numeric.map(label), (low_cut, high_cut)


def build_uploaded_descriptive_patterns(integrated):
    required_columns = {"GDP Growth", "Inflation", "Private Sector Credit"}
    if not required_columns.issubset(integrated.columns):
        return None, "Uploaded integrated data does not contain GDP Growth, Inflation, and Private Sector Credit."
    data = integrated.dropna(subset=["GDP Growth"]).copy()
    if data.empty:
        return None, "No non-missing GDP Growth observations are available."
    data["Uploaded Outcome"] = np.where(
        pd.to_numeric(data["GDP Growth"], errors="coerce") > 0,
        "Positive Growth",
        "Zero/Negative Growth",
    )
    base_zero_rate = float((data["Uploaded Outcome"] == "Zero/Negative Growth").mean())
    data["Inflation Category"], inflation_edges = uploaded_tertile_categories(data["Inflation"])
    data["Private Credit Category"], credit_edges = uploaded_tertile_categories(data["Private Sector Credit"])

    single_rows = []
    for category_column, label in [
        ("Inflation Category", "Inflation"),
        ("Private Credit Category", "Private Credit"),
    ]:
        for category in ["Low", "Medium", "High"]:
            subset = data[data[category_column] == category]
            if subset.empty:
                continue
            zero_rate = float((subset["Uploaded Outcome"] == "Zero/Negative Growth").mean())
            single_rows.append({
                "Condition": f"{label} = {category}",
                "Observations": int(len(subset)),
                "Zero/Negative Growth Share": zero_rate,
                "Positive Growth Share": 1 - zero_rate,
                "Mean GDP Growth (%)": float(pd.to_numeric(subset["GDP Growth"], errors="coerce").mean()),
                "Relative Zero/Negative Rate": (zero_rate / base_zero_rate) if base_zero_rate > 0 else np.nan,
            })

    combo_rows = []
    paired = data.dropna(subset=["Inflation Category", "Private Credit Category"])
    for (inflation_category, credit_category), subset in paired.groupby(
        ["Inflation Category", "Private Credit Category"]
    ):
        if subset.empty:
            continue
        zero_rate = float((subset["Uploaded Outcome"] == "Zero/Negative Growth").mean())
        combo_rows.append({
            "Condition": f"Inflation = {inflation_category} & Private Credit = {credit_category}",
            "Observations": int(len(subset)),
            "Zero/Negative Growth Share": zero_rate,
            "Positive Growth Share": 1 - zero_rate,
            "Mean GDP Growth (%)": float(pd.to_numeric(subset["GDP Growth"], errors="coerce").mean()),
            "Relative Zero/Negative Rate": (zero_rate / base_zero_rate) if base_zero_rate > 0 else np.nan,
        })
    combo_rows.sort(key=lambda row: row["Zero/Negative Growth Share"], reverse=True)

    return {
        "single_rows": single_rows,
        "combo_rows": combo_rows,
        "outcome_counts": data["Uploaded Outcome"].value_counts().to_dict(),
        "base_zero_rate": base_zero_rate,
        "thresholds": {"Inflation": inflation_edges, "Private Credit": credit_edges},
        "rows": len(data),
    }, None


# ============================================================
# EXECUTION LIFECYCLE AND SESSION STATE
# ============================================================

STATUS_WAITING = "Waiting for uploads"
STATUS_VALIDATING = "Validating"
STATUS_READY = "Ready to process"
STATUS_PROCESSING = "Processing"
STATUS_COMPLETED = "Completed"
STATUS_FAILED = "Failed"

LIFECYCLE_STEPS = [
    STATUS_WAITING,
    STATUS_VALIDATING,
    STATUS_READY,
    STATUS_PROCESSING,
    STATUS_COMPLETED,
    STATUS_FAILED,
]

OFFICIAL_FILENAMES = {
    "historical": "historical_economic_growth_kdd_dataset.csv",
    "inflation": "world_bank_inflation_FP.CPI.TOTL.ZG.csv",
    "private_sector_credit": "world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv",
}

state_defaults = {
    "kdd_status": STATUS_WAITING,
    "kdd_validation": None,
    "kdd_results": None,
    "kdd_error": None,
    "kdd_execution_id": None,
    "kdd_last_run_at": None,
    "kdd_upload_signature": (),
    "kdd_bootstrapped": False,
}
for key, default in state_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

if not st.session_state.kdd_bootstrapped:
    st.session_state.kdd_bootstrapped = True
    kdd.reset_databases(DATABASE_DIR)


def _status_tone(status):
    if status == STATUS_COMPLETED:
        return "ok"
    if status in {STATUS_READY, STATUS_PROCESSING, STATUS_FAILED}:
        return "warn"
    return "neutral"


def _clear_execution_state(status=STATUS_WAITING, error=None):
    st.session_state.kdd_results = None
    st.session_state.kdd_validation = None
    st.session_state.kdd_error = error
    st.session_state.kdd_execution_id = None
    st.session_state.kdd_last_run_at = None
    st.session_state.kdd_status = status
    kdd.reset_databases(DATABASE_DIR)


def _upload_signature(uploaded_files):
    if not uploaded_files:
        return ()
    parts = []
    for item in uploaded_files:
        name = getattr(item, "name", "uploaded_file")
        raw = item.getvalue() if hasattr(item, "getvalue") else bytes(item)
        parts.append((str(name), kdd.sha256_bytes(raw)))
    return tuple(sorted(parts))


def _sync_upload_state(uploaded_files):
    signature = _upload_signature(uploaded_files)
    previous = st.session_state.get("kdd_upload_signature", ())
    if previous == signature:
        return False
    if previous != () or st.session_state.kdd_results is not None:
        _clear_execution_state(STATUS_WAITING)
    st.session_state.kdd_upload_signature = signature
    st.session_state.kdd_status = STATUS_VALIDATING
    validation = kdd.validate_uploads(uploaded_files or [])
    st.session_state.kdd_validation = validation
    if validation["file_count"] == 0:
        status = STATUS_WAITING
    elif validation["file_count"] < 3:
        status = STATUS_WAITING
    else:
        status = STATUS_READY if validation["all_valid"] else STATUS_FAILED
    st.session_state.kdd_status = status
    st.session_state.kdd_error = None
    return previous != () or validation["file_count"] > 0


def _results_ready():
    results = st.session_state.get("kdd_results")
    if st.session_state.get("kdd_status") != STATUS_COMPLETED or not isinstance(results, dict):
        return False
    validation = st.session_state.get("kdd_validation")
    if not validation or not validation.get("all_valid"):
        return False
    return results.get("validation", {}).get("signature") == validation.get("signature")


def _execute_uploaded_files(uploaded_files):
    validation = st.session_state.get("kdd_validation")
    if not validation or not validation.get("all_valid"):
        st.session_state.kdd_status = STATUS_FAILED
        st.session_state.kdd_error = "Processing was blocked because the uploaded files did not pass validation."
        st.rerun()
    st.session_state.kdd_status = STATUS_PROCESSING
    st.session_state.kdd_results = None
    st.session_state.kdd_error = None
    st.session_state.kdd_execution_id = None
    st.session_state.kdd_last_run_at = None
    kdd.reset_databases(DATABASE_DIR)
    try:
        with st.spinner("Executing the complete KDD workflow on the uploaded datasets..."):
            results = kdd.run_kdd_pipeline(uploaded_files, db_dir=DATABASE_DIR)
    except Exception as exc:
        try:
            kdd.reset_databases(DATABASE_DIR)
        except Exception:
            pass
        st.session_state.kdd_results = None
        st.session_state.kdd_status = STATUS_FAILED
        st.session_state.kdd_error = f"{type(exc).__name__}: {exc}"
        st.session_state.kdd_execution_id = None
        st.session_state.kdd_last_run_at = None
        st.rerun()
    else:
        results["upload_signature"] = validation.get("signature")
        results["uploaded_file_names"] = [info["name"] for info in validation.get("content_manifest", [])]
        st.session_state.kdd_results = results
        st.session_state.kdd_status = STATUS_COMPLETED
        st.session_state.kdd_error = None
        st.session_state.kdd_execution_id = results.get("execution_id")
        st.session_state.kdd_last_run_at = results.get("completed_at")
        st.rerun()


def _execution_summary_payload(results):
    return kdd.execution_summary_payload(results)


def _render_locked_page(eyebrow, title, subtitle):
    page_header(eyebrow, title, subtitle)
    status = st.session_state.kdd_status
    info_callout(
        "No analytical results available yet",
        "The dashboard starts analytically empty. Upload all three official datasets on Executive Overview and click "
        "Process KDD Workflow. This page will only display outputs generated by that successful execution. "
        f"Current workflow status: <strong>{html.escape(status)}</strong>.",
        tone="warning",
    )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-mark">EA</div>
            <div class="brand-title">Economic Analytics Dashboard</div>
            <div class="brand-subtitle">Upload-driven KDD workflow for economic growth analysis</div>
        </div>
        <div class="nav-kicker">Analytics workspace</div>
        """,
        unsafe_allow_html=True,
    )
    selected_page = st.radio(
        "Navigation",
        PAGES,
        key="app_section",
        label_visibility="collapsed",
    )
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="nav-kicker">Workspace status</div>', unsafe_allow_html=True)
    current_status = st.session_state.kdd_status
    validation = st.session_state.kdd_validation or {}
    roles = validation.get("roles", {})
    provided_count = sum(1 for item in roles.values() if item.get("provided"))
    valid_count = sum(1 for item in roles.values() if item.get("valid"))
    st.markdown(
        f"""
        <div class="sidebar-status">
            <div class="status-row"><span>KDD workflow</span><span class="pill {_status_tone(current_status)}">{html.escape(current_status)}</span></div>
            <div class="status-row"><span>Required uploads</span><strong>{provided_count}/3 provided</strong></div>
            <div class="status-row"><span>Validation</span><strong>{valid_count}/3 valid</strong></div>
            <div class="status-row"><span>Classification</span><span class="pill neutral">Saved model inference</span></div>
            <div class="status-row"><span>Association rules</span><span class="pill neutral">Fresh per execution</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The dashboard remains analytically empty until all three official datasets pass validation and processing succeeds. "
        "Saved reference models are reused for inference only; Apriori executes on the uploaded data each time. "
        "The Economic Analysis Mart covers 1960–2025 in the upload workflow."
    )


# ============================================================
# EXECUTIVE OVERVIEW / UPLOAD AND EXECUTION
# ============================================================

def _render_required_dataset_cards(validation):
    role_status = (validation or {}).get("roles", {})
    columns = st.columns(3)
    for column, role in zip(columns, ["historical", "inflation", "private_sector_credit"]):
        spec = kdd.ROLE_SPECS[role]
        status_info = role_status.get(role, {})
        provided = bool(status_info.get("provided"))
        valid = bool(status_info.get("valid"))
        if valid:
            label, tone = "Validated", "ok"
        elif provided:
            label, tone = "Invalid", "warn"
        else:
            label, tone = "Missing", "neutral"
        expected_name = OFFICIAL_FILENAMES[role]
        file_info = status_info.get("file") or {}
        file_line = ""
        if file_info:
            file_line = (
                f'<div class="table-caption"><strong>Uploaded:</strong> {html.escape(str(file_info.get("name", "")))} '
                f'({int(file_info.get("size", 0)):,} bytes)</div>'
            )
            if file_info.get("summary"):
                file_line += f'<p>{html.escape(str(file_info["summary"]))}</p>'
        errors = status_info.get("errors") or []
        error_html = ""
        if errors:
            error_html = (
                '<ul style="margin-top:8px;color:#B42318;">'
                + "".join(f"<li>{html.escape(str(error))}</li>" for error in errors[:5])
                + "</ul>"
            )
        with column:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
                        <h4 style="margin:0;">{html.escape(spec["label"])}</h4>
                        <span class="pill {tone}">{label}</span>
                    </div>
                    <p style="margin-top:8px;">{html.escape(spec["description"])}</p>
                    <div class="table-caption"><strong>Official file:</strong> {html.escape(expected_name)}<br>
                    File names may be changed; contents and schema are validated.</div>
                    {file_line}
                    {error_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_overview():
    page_header(
        "Upload-driven KDD workflow",
        "Economic Growth Knowledge Discovery Dashboard",
        "Upload the three official project datasets to validate, preprocess, transform, mine, evaluate, and load results into the warehouse and data mart. No analytical results are displayed before a successful processing run.",
    )

    st.markdown("## Project objective")
    summary_card(
        "What this dashboard does",
        [
            "Performs the complete KDD process on the three project datasets: selection, preprocessing, transformation, mining, and interpretation/evaluation.",
            "Reuses the saved reference classification pipeline and fitted models for inference on the uploaded panel without retraining.",
            "Executes Apriori fresh on the uploaded historical data every time processing runs, using the established discretization and threshold methodology.",
            "Populates the SQLite warehouse and Economic Analysis Data Mart from the current successful execution only; missing values remain distinct from zero.",
            "Keeps the dashboard analytically empty until the user uploads all three official datasets and explicitly runs processing.",
        ],
    )

    st.markdown("## Required datasets")
    st.markdown(
        '<div class="section-note">Upload all three files together. Validation checks actual content, structure, indicator identity, identifiers, and coverage; renamed files with correct contents are accepted.</div>',
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        "Upload the three official KDD datasets",
        type=["csv", "parquet"],
        accept_multiple_files=True,
        key="kdd_uploader",
    )
    changed = _sync_upload_state(uploaded_files)
    if changed:
        st.rerun()

    validation = st.session_state.kdd_validation or {}
    _render_required_dataset_cards(validation)

    status = st.session_state.kdd_status
    if status == STATUS_COMPLETED:
        status_title = "Workflow status: Completed"
        status_body = (
            "The uploaded datasets passed validation and the complete KDD workflow executed successfully. "
            "Results on all pages below are generated from this current execution."
        )
        status_tone = "teal"
    elif status == STATUS_FAILED:
        status_title = "Workflow status: Failed"
        error_text = st.session_state.kdd_error or "; ".join(validation.get("errors", [])) or "Processing failed."
        status_body = f"The current dataset set cannot be processed: {html.escape(str(error_text))}"
        status_tone = "danger"
    elif status == STATUS_READY:
        status_title = "Workflow status: Ready to process"
        status_body = "All three official datasets are present and validated. Click Process KDD Workflow to run the KDD stages."
        status_tone = "warning"
    elif status == STATUS_PROCESSING:
        status_title = "Workflow status: Processing"
        status_body = "The KDD workflow is executing on the uploaded files."
        status_tone = "warning"
    else:
        status_title = "Workflow status: Waiting for uploads"
        if validation.get("file_count", 0):
            status_body = (
                f"{validation.get('file_count', 0)} of 3 required datasets uploaded. "
                "Processing stays disabled until exactly the three required datasets pass content validation."
            )
        else:
            status_body = "Upload the three official datasets above. Processing is disabled until all three pass content validation."
        status_tone = "warning"

    st.markdown("## Execution lifecycle")
    info_callout(status_title, status_body, tone=status_tone)
    step_columns = st.columns(6)
    for column, step in zip(step_columns, LIFECYCLE_STEPS):
        active = step == status
        step_tone = _status_tone(step) if active else "neutral"
        with column:
            st.markdown(
                f"""
                <div class="metric-def-card" style="min-height:86px;">
                    <div class="metric-name">{html.escape(step)}</div>
                    <span class="pill {step_tone}">{"Current" if active else "Lifecycle"}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if validation.get("errors"):
        with st.expander("Dataset validation errors", expanded=True):
            for error in validation["errors"]:
                st.write(f"- {error}")
    if validation.get("files") and validation.get("file_count", 0) == 3 and not validation.get("all_valid"):
        info_callout(
            "Validation failed",
            "At least one uploaded file does not match the required dataset contents. Review the per-dataset errors above and replace the affected file.",
            tone="danger",
        )
    elif validation.get("file_count", 0) in (1, 2):
        info_callout(
            "Incomplete upload set",
            "One or two uploaded datasets are not sufficient. Processing is blocked until all three required datasets are present and valid.",
            tone="warning",
        )

    can_process = status == STATUS_READY and bool(validation.get("all_valid"))
    process_clicked = st.button(
        "Process KDD Workflow",
        type="primary",
        disabled=not can_process,
        key="kdd_process_button",
    )
    st.caption(
        "Processing is enabled only after all three official datasets pass content validation. "
        "Replacing any uploaded file invalidates previous results and requires processing again."
    )
    if process_clicked and can_process:
        _execute_uploaded_files(uploaded_files)

    if _results_ready():
        results = st.session_state.kdd_results
        st.markdown("## Current execution summary")
        info_callout(
            "Results unlocked for this execution",
            f"Execution <strong>{html.escape(str(results['execution_id']))}</strong> completed at "
            f"{html.escape(str(results['completed_at']))}. Use the navigation to explore stages, classification, "
            "association rules, interpretation, and the populated warehouse/data mart.",
            tone="teal",
        )
        integration = results["transformation"]["integration_structure"]
        classification = results["classification"]
        selected_model = classification["info"]["selected_model"]
        selected_test = classification["metrics"][selected_model]["test"]
        association = results["association"]
        summary_columns = st.columns(4)
        summary_columns[0].metric("Integrated country-year rows", f"{integration['rows']:,}")
        summary_columns[1].metric("Entities in integrated data", f"{integration['entities']:,}")
        summary_columns[2].metric(f"{classification['info']['selected_model_label']} test macro F1", fmt4(selected_test["macro_f1"]))
        summary_columns[3].metric("Filtered association rules", f"{association['report']['counts']['filtered_ranked_rules']:,}")
        st.caption(
            f"Integrated coverage: {integration['year_min']}–{integration['year_max']} · "
            f"Warehouse fact rows: {results['databases']['validation']['warehouse'].get('fact_rows', 0):,} · "
            f"Mart fact rows: {results['databases']['validation']['mart'].get('fact_rows', 0):,}"
        )


# ============================================================
# DATA PREPARATION (KDD STAGES 1-3)
# ============================================================

def render_data_preparation():
    page_header(
        "KDD stages 1–3",
        "Data Preparation and Transformation",
        "Selection, preprocessing, data-quality treatment, and analytical transformation outputs generated from the current uploaded datasets and execution.",
    )
    if not _results_ready():
        _render_locked_page("KDD stages 1–3", "Data Preparation and Transformation", "Selection, preprocessing, and transformation outputs are generated only after a successful execution.")
        return
    results = st.session_state.kdd_results
    selection = results["selection"]
    prep = results["preparation"]
    quality = prep["quality"]
    transformation = results["transformation"]
    association = results["association"]

    st.markdown("## Stage 1: Data Selection")
    selection_rows = [
        {
            "Dataset role": "Historical prepared panel",
            "Uploaded file": selection["historical_dataset"]["file_name"],
            "Rows": selection["historical_dataset"]["rows"],
            "Attributes": selection["historical_dataset"]["attributes"],
            "Coverage": f"{selection['historical_dataset']['countries']} countries, {selection['historical_dataset']['year_min']}–{selection['historical_dataset']['year_max']}",
            "SHA-256": selection["historical_dataset"]["sha256"],
        },
        {
            "Dataset role": "World Bank inflation series (FP.CPI.TOTL.ZG)",
            "Uploaded file": selection["inflation_dataset"]["file_name"],
            "Rows": selection["inflation_dataset"]["rows"],
            "Attributes": selection["inflation_dataset"]["attributes"],
            "Coverage": f"{selection['inflation_dataset']['entities']} entities, {selection['inflation_dataset']['year_min']}–{selection['inflation_dataset']['year_max']}",
            "SHA-256": selection["inflation_dataset"]["sha256"],
        },
        {
            "Dataset role": "World Bank private-sector credit series (FS.AST.PRVT.GD.ZS)",
            "Uploaded file": selection["private_sector_credit_dataset"]["file_name"],
            "Rows": selection["private_sector_credit_dataset"]["rows"],
            "Attributes": selection["private_sector_credit_dataset"]["attributes"],
            "Coverage": f"{selection['private_sector_credit_dataset']['entities']} entities, {selection['private_sector_credit_dataset']['year_min']}–{selection['private_sector_credit_dataset']['year_max']}",
            "SHA-256": selection["private_sector_credit_dataset"]["sha256"],
        },
    ]
    st.dataframe(pd.DataFrame(selection_rows), width="stretch", hide_index=True)
    st.caption(
        f"Common identifiers: {', '.join(selection['common_identifiers'])} · "
        f"Entity scope: {selection['entity_scope']} · Temporal scope: {selection['temporal_scope']}"
    )
    summary_card(
        "Selected attributes and analytical roles",
        [
            "Historical panel: current-year GDP growth outcome, binary growth target, eight lagged macroeconomic predictors, region, income group, and chronological split.",
            "Inflation and private-sector credit WDI series: current-year annual indicators for integration into the warehouse and Economic Analysis Data Mart.",
            "Association-rule inputs: five selected lagged indicators plus the growth outcome, with lagged measures also used in classification features.",
        ],
    )

    st.markdown("## Stage 2: Data Preprocessing")
    quality_columns = st.columns(4)
    quality_columns[0].metric("Raw historical rows", f"{quality['raw_rows']:,}")
    quality_columns[1].metric("Usable rows", f"{quality['usable_rows']:,}")
    quality_columns[2].metric("Unusable rows", f"{quality['unusable_rows']:,}")
    quality_columns[3].metric("Duplicates detected", f"{quality['duplicate_country_year_rows_detected']:,}")

    quality_columns_2 = st.columns(4)
    quality_columns_2[0].metric("Countries retained", f"{quality['countries']:,}")
    quality_columns_2[1].metric("Historical coverage", f"{quality['year_min']}–{quality['year_max']}")
    quality_columns_2[2].metric("Feature outlier cells", f"{quality['outlier_summary']['outlier_cells']:,}")
    quality_columns_2[3].metric(
        "Rows with ≥1 feature outlier",
        f"{quality['outlier_summary']['unique_rows_with_outliers']:,} ({quality['outlier_summary']['rows_with_outliers_pct']:.2f}%)",
    )

    st.markdown("### Historical missing-value analysis")
    st.dataframe(quality["missing_table"], width="stretch", hide_index=True)
    st.markdown("### Historical outlier diagnostics (IQR)")
    st.dataframe(quality["outlier_table"], width="stretch", hide_index=True)
    st.caption(
        f"Feature outliers: {quality['outlier_summary']['outlier_cells']:,} cells across "
        f"{quality['outlier_summary']['unique_rows_with_outliers']:,} rows; treatment: {quality['outlier_summary']['treatment']}. "
        f"Outcome diagnostics separately identified {quality['outcome_outlier_summary']['outlier_cells']:,} outcome outlier cell(s) across "
        f"{quality['outcome_outlier_summary']['unique_rows_with_outliers']:,} rows."
    )

    st.markdown("### Unusable-record and consistency checks")
    unusable_rows = [
        {"Check": name.replace("_", " "), "Rows flagged": count}
        for name, count in quality["unusable_reasons"].items()
    ]
    st.dataframe(pd.DataFrame(unusable_rows), width="stretch", hide_index=True)
    st.dataframe(
        pd.DataFrame([
            {"Check": "Invalid country code rows", "Rows": quality["invalid_country_code_rows"]},
            {"Check": "Invalid year rows", "Rows": quality["invalid_year_rows"]},
            {"Check": "Missing outcome rows", "Rows": quality["missing_outcome_rows"]},
            {"Check": "Insufficient lag feature rows (<3 observed)", "Rows": quality["insufficient_lag_feature_rows"]},
            {"Check": "Outcome/label sign mismatch rows", "Rows": quality["label_sign_mismatch_rows"]},
            {"Check": "Original split mismatches recomputed", "Rows": quality["original_split_mismatches_recomputed"]},
        ]),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### Official WDI series quality")
    wdi_rows = []
    for label, block in [("Inflation (FP.CPI.TOTL.ZG)", prep["inflation_quality"]), ("Private-sector credit (FS.AST.PRVT.GD.ZS)", prep["credit_quality"])]:
        wdi_rows.append({
            "Indicator": label,
            "Entities": block["entities"],
            "Coverage": f"{block['year_min']}–{block['year_max']} ({block['year_count']} years)",
            "Matrix cells": block["total_cells"],
            "Missing cells": block["missing_cells"],
            "Missing %": round(block["missing_pct"], 2),
            "Observed cells": block["observed_cells"],
            "Long rows with observation": block["long_rows_with_observation"],
            "Duplicates dropped": block["duplicates_dropped"],
            "Observed min": round(block["observed_min"], 4) if block["observed_min"] is not None else None,
            "Observed max": round(block["observed_max"], 4) if block["observed_max"] is not None else None,
        })
    st.dataframe(pd.DataFrame(wdi_rows), width="stretch", hide_index=True)
    for label, key in [("Inflation", "inflation_quality"), ("Private-sector credit", "credit_quality")]:
        with st.expander(f"{label} outlier diagnostics"):
            st.dataframe(prep[key]["outlier_table"], width="stretch", hide_index=True)

    st.markdown("### Lag consistency cross-checks")
    cross_rows = []
    for name, check in prep["cross_checks"].items():
        cross_rows.append({
            "Indicator": name.replace("_", " ").title(),
            "Overlap rows": check["overlap_rows"],
            "Observed pairs compared": check["observed_pairs"],
            "Missing pairs": check["missing_pairs"],
            "Matching values": check["matching_values"],
            "Mismatched values": check["mismatched_values"],
            "Matching % of observed": round(check["matching_pct"], 2),
            "Max abs diff": check["max_abs_diff"],
            "All observed match": "Yes" if check["all_observed_values_match"] else "No",
        })
    st.dataframe(pd.DataFrame(cross_rows), width="stretch", hide_index=True)
    st.caption("Cross-checks compare the uploaded official year t-1 value with the prepared historical lag column at year t; missing pairs are reported separately and excluded from the match rate.")

    summary_card(
        "Preprocessing treatment policies",
        [
            f"Missing features: {quality['treatment']['missing_features']}",
            f"Outliers: {quality['treatment']['outliers']}",
            f"Duplicates: {quality['treatment']['duplicates']}",
            f"Identifiers: {quality['treatment']['identifiers']}",
        ],
    )

    st.markdown("## Stage 3: Data Transformation")
    integration = transformation["integration_structure"]
    integration_columns = st.columns(4)
    integration_columns[0].metric("Integrated rows", f"{integration['rows']:,}")
    integration_columns[1].metric("Integrated entities", f"{integration['entities']:,}")
    integration_columns[2].metric("Integrated years", f"{integration['years']:,}")
    integration_columns[3].metric("Coverage", f"{integration['year_min']}–{integration['year_max']}")
    st.caption(
        f"Integration keys: {', '.join(integration['common_keys'])} · Grain: {integration['grain']} · "
        f"Measures: {', '.join(integration['measures'])} · Missing preserved as NULL; all-null measure rows dropped: {integration['all_null_measure_rows_dropped']}."
    )

    st.markdown("### Classification analytical structure")
    split_rows = [
        {"Split": SPLIT_LABELS.get(split, split), "Rule": rule, "Rows": results["classification"]["info"]["split_sizes"].get(split)}
        for split, rule in transformation["classification_structure"]["splits"].items()
    ]
    st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)
    st.caption(
        f"Target: {transformation['classification_structure']['target']} · "
        f"Features: {', '.join(display_feature_name(feature) for feature in transformation['classification_structure']['features'])}"
    )
    st.caption(transformation["classification_structure"]["preprocessing_reuse"])

    st.markdown("### Association-rule discretization structure")
    threshold_rows = []
    for name, info in association["thresholds"].items():
        if info.get("kind") == "zero_boundary_plus_positive_median":
            cutoff = info.get("low_positive_max")
            rule = f"<= {info.get('negative_zero_max', 0.0):.4f}: Negative/Zero; ({info.get('negative_zero_max', 0.0):.4f}, {cutoff:.4f}]: Low Positive; > {cutoff:.4f}: High Positive"
        else:
            low = info.get("low_max_inclusive")
            medium = info.get("medium_max_inclusive")
            rule = f"<= {low:.4f}: Low; ({low:.4f}, {medium:.4f}]: Medium; > {medium:.4f}: High"
        counts = info.get("category_counts", {})
        threshold_rows.append({
            "Indicator": name,
            "Column": info.get("column"),
            "Method": info.get("kind"),
            "Threshold rule": rule,
            "Category counts": ", ".join(f"{key}={value}" for key, value in counts.items()),
        })
    st.dataframe(pd.DataFrame(threshold_rows), width="stretch", hide_index=True)
    st.caption(
        f"Association mining grain: {transformation['association_structure']['grain']} · "
        f"Outcome: {transformation['association_structure']['outcome']} · "
        f"Missing strategy: {transformation['association_structure']['missing_strategy']}"
    )
    summary_card(
        "Transformation outputs",
        [
            f"Analytical integrated table contains {integration['rows']:,} country-year rows across {integration['years']} years; measures are GDP Growth, Inflation, and Private Sector Credit.",
            f"Classification uses {len(transformation['classification_structure']['features'])} raw lagged predictors with the saved preprocessing pipeline and chronological train/validation/test splits.",
            f"Association mining uses {len(association['item_order'])} binary items per transaction; {association['report']['dataset']['analysis_rows']:,} complete-case rows were available for Apriori.",
            "All transformations are derived from the uploaded datasets; no development-time analytical table is displayed as a current result.",
        ],
    )


# ============================================================
# UPLOADED DATA KDD / EXECUTION SUMMARY
# ============================================================

def render_uploaded_kdd():
    page_header(
        "Execution summary",
        "End-to-End KDD Pipeline",
        "Provenance, stage completion, verification checks, and downloadable outputs from the current uploaded-data execution.",
    )
    if not _results_ready():
        _render_locked_page("Execution summary", "End-to-End KDD Pipeline", "Execution provenance and outputs appear after the uploaded datasets pass validation and processing succeeds.")
        return
    results = st.session_state.kdd_results
    meta = results["pipeline_meta"]
    classification = results["classification"]
    association = results["association"]
    verification = results["verification"]

    st.markdown("## Stage completion")
    stage_columns = st.columns(3)
    stage_cards = [
        ("Stage 1", "Data Selection", "Indicators, attributes, entities, periods, and identifiers selected from uploaded content.", "Completed"),
        ("Stage 2", "Data Preprocessing", "Missing values, duplicates, outliers, consistency, identifier checks, unusable rows, and quality reporting executed.", "Completed"),
        ("Stage 3", "Data Transformation", "Uploaded datasets integrated by Country Code and Year; analytical features and transaction inputs prepared.", "Completed"),
        ("Stage 4A", "Classification", f"Saved reference models evaluated by inference only ({classification['info']['selected_model_label']} highlighted); no retraining.", "Completed"),
        ("Stage 4B", "Association-rule mining", f"Apriori executed fresh on uploaded data: {association['report']['counts']['filtered_ranked_rules']:,} filtered rules.", "Completed"),
        ("Stage 5", "Interpretation & Evaluation", "Findings, limitations, and implications generated from current execution outputs.", "Completed"),
    ]
    for index, (step, title, description, status_text) in enumerate(stage_cards):
        with stage_columns[index % 3]:
            workflow_card(step, title, description, status_text, "ok")
            if index == 2:
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    st.markdown("## Execution provenance")
    provenance = [
        ("Execution ID", results["execution_id"]),
        ("Started at (UTC)", results["started_at"]),
        ("Completed at (UTC)", results["completed_at"]),
        ("Upload signature", results["validation"].get("signature")),
        ("Model retrained during execution", "No" if meta["model_retrained"] is False else "Yes"),
        ("Saved reference model reuse only", "Yes" if meta["saved_model_reuse_only"] else "No"),
        ("Apriori executed on uploaded data", "Yes" if meta["apriori_executed_on_uploaded_data"] else "No"),
        ("Saved reference rules loaded", "Yes" if meta["saved_reference_rules_loaded"] else "No"),
        ("Warehouse fact rows", f"{results['databases']['validation']['warehouse'].get('fact_rows', 0):,}"),
        ("Mart fact rows", f"{results['databases']['validation']['mart'].get('fact_rows', 0):,}"),
        ("Execution artifacts directory", results.get("artifacts_dir", "Not persisted")),
    ]
    st.dataframe(pd.DataFrame(provenance, columns=["Item", "Value"]), width="stretch", hide_index=True)

    st.markdown("### Uploaded content manifest")
    manifest = pd.DataFrame(results["content_manifest"])
    st.dataframe(manifest, width="stretch", hide_index=True)

    st.markdown("## Verification checks")
    check_rows = [
        ("Classification used saved models without retraining", verification.get("classification_no_retraining")),
        ("Saved feature schema matched uploaded data", verification.get("saved_feature_schema_verified")),
        ("Apriori executed fresh on uploaded data", verification.get("apriori_executed_fresh")),
        ("Association metrics verified against transaction matrix", verification.get("association_metrics_verified")),
        ("Warehouse fact rows match integrated rows", verification.get("warehouse_fact_rows") == verification.get("integrated_rows")),
        ("Mart fact rows match integrated rows", verification.get("mart_fact_rows") == verification.get("integrated_rows")),
        ("Warehouse orphan keys absent", verification.get("warehouse_orphan_keys") == 0),
        ("Mart foreign-key violations absent", verification.get("mart_foreign_key_violations") == 0),
    ]
    st.dataframe(
        pd.DataFrame([
            {"Check": name, "Result": "Pass" if value else "Fail"}
            for name, value in check_rows
        ]),
        width="stretch",
        hide_index=True,
    )
    summary_card(
        "Verification detail",
        [
            f"Integrated rows: {verification.get('integrated_rows'):,}; warehouse fact rows: {verification.get('warehouse_fact_rows'):,}; mart fact rows: {verification.get('mart_fact_rows'):,}.",
            f"Warehouse orphan keys: {verification.get('warehouse_orphan_keys')}; mart foreign-key violations: {verification.get('mart_foreign_key_violations')}.",
            "Association-rule verification details are available on the Association Rules page; classification details are on the Classification page.",
        ],
    )

    st.markdown("## Download execution outputs")
    download_columns = st.columns(3)
    missing_csv = results["preparation"]["quality"]["missing_table"].to_csv(index=False).encode("utf-8")
    rules_csv = association["filtered_rules"].to_csv(index=False).encode("utf-8")
    predictions_csv = classification["predictions"]["test"].to_csv(index=False).encode("utf-8")
    summary_json = json.dumps(_execution_summary_payload(results), indent=2, ensure_ascii=True).encode("utf-8")
    download_columns[0].download_button("Historical missing-value report (CSV)", data=missing_csv, file_name=f"missing_values_{results['execution_id']}.csv", mime="text/csv", key="download_missing_csv")
    download_columns[1].download_button("Filtered association rules (CSV)", data=rules_csv, file_name=f"filtered_rules_{results['execution_id']}.csv", mime="text/csv", key="download_rules_csv")
    download_columns[2].download_button("Execution summary (JSON)", data=summary_json, file_name=f"execution_summary_{results['execution_id']}.json", mime="application/json", key="download_summary_json")
    st.download_button("Test-split predictions (CSV)", data=predictions_csv, file_name=f"test_predictions_{results['execution_id']}.csv", mime="text/csv", key="download_predictions_csv")


# ============================================================
# WAREHOUSE AND ECONOMIC ANALYSIS DATA MART
# ============================================================

def _mart_query_options():
    return {
        "Average indicators by year (countries only)": """
            SELECT Year,
                   COUNT(*) AS Records,
                   COUNT(GDP_Growth) AS GDP_Growth_Non_Null,
                   ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth,
                   COUNT(Inflation) AS Inflation_Non_Null,
                   ROUND(AVG(Inflation), 3) AS Avg_Inflation,
                   COUNT(Private_Sector_Credit) AS Credit_Non_Null,
                   ROUND(AVG(Private_Sector_Credit), 3) AS Avg_Private_Credit
            FROM VW_Country_Economic_Indicators
            GROUP BY Year
            ORDER BY Year
        """,
        "Top 10 countries by average GDP growth (full period)": """
            SELECT Country_Code, Country_Name,
                   COUNT(GDP_Growth) AS Years_With_GDP_Growth,
                   ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth
            FROM VW_Country_Economic_Indicators
            GROUP BY Country_Code, Country_Name
            HAVING COUNT(GDP_Growth) > 0
            ORDER BY Avg_GDP_Growth DESC
            LIMIT 10
        """,
        "Highest inflation in latest year (countries only)": """
            SELECT Country_Code, Country_Name, Year,
                   ROUND(Inflation, 3) AS Inflation,
                   ROUND(GDP_Growth, 3) AS GDP_Growth,
                   ROUND(Private_Sector_Credit, 3) AS Private_Sector_Credit
            FROM VW_Country_Economic_Indicators
            WHERE Year = (SELECT MAX(Year) FROM Dim_Year)
              AND Inflation IS NOT NULL
            ORDER BY Inflation DESC
            LIMIT 10
        """,
        "Average indicators by income group (countries only)": """
            SELECT Income_Group,
                   COUNT(DISTINCT Country_Code) AS Countries,
                   COUNT(Inflation) AS Inflation_Observations,
                   ROUND(AVG(GDP_Growth), 3) AS Avg_GDP_Growth,
                   ROUND(AVG(Inflation), 3) AS Avg_Inflation,
                   ROUND(AVG(Private_Sector_Credit), 3) AS Avg_Private_Credit
            FROM VW_Country_Economic_Indicators
            GROUP BY Income_Group
            ORDER BY Income_Group
        """,
        "Regional / economic aggregates in latest year": """
            SELECT Country_Code, Country_Name, Year,
                   ROUND(GDP_Growth, 3) AS GDP_Growth,
                   ROUND(Inflation, 3) AS Inflation,
                   ROUND(Private_Sector_Credit, 3) AS Private_Sector_Credit
            FROM VW_Regional_Economic_Indicators
            WHERE Year = (SELECT MAX(Year) FROM Dim_Year)
            ORDER BY Country_Name
        """,
    }


def render_warehouse_mart():
    page_header(
        "Storage layer",
        "Warehouse and Economic Analysis Data Mart",
        "SQLite tables, dimensions, facts, views, integrity checks, and queries populated from the current successful execution.",
    )
    if not _results_ready():
        _render_locked_page("Storage layer", "Warehouse and Economic Analysis Data Mart", "Warehouse and data mart records are populated only by a current successful execution.")
        return
    results = st.session_state.kdd_results
    databases = results["databases"]
    validation = databases["validation"]
    warehouse_path = Path(databases["warehouse_path"])
    mart_path = Path(databases["mart_path"])
    if not warehouse_path.exists() or not mart_path.exists():
        st.error("The execution database files are missing from the expected location. Reprocess the uploaded datasets.")
        return

    warehouse_tab, mart_tab = st.tabs(["Warehouse", "Economic Analysis Data Mart"])

    with warehouse_tab:
        st.markdown("## SQLite data warehouse")
        warehouse_validation = validation.get("warehouse", {})
        fact_rows = warehouse_validation.get("fact_rows", 0)
        staging_counts = warehouse_validation.get("row_counts", {})
        metric_columns = st.columns(4)
        metric_columns[0].metric("Fact rows", f"{fact_rows:,}")
        metric_columns[1].metric("Historical staging rows", f"{staging_counts.get('staging_historical_kdd_dataset', 0):,}")
        metric_columns[2].metric("Inflation staging rows", f"{staging_counts.get('staging_wb_inflation', 0):,}")
        metric_columns[3].metric("Credit staging rows", f"{staging_counts.get('staging_wb_private_sector_credit', 0):,}")
        st.caption(
            f"Duplicate fact keys: {warehouse_validation.get('duplicate_fact_keys', 0)} · "
            f"Orphan country keys: {warehouse_validation.get('orphan_country_keys', 0)} · "
            f"Orphan year keys: {warehouse_validation.get('orphan_year_keys', 0)} · "
            f"All-null measure rows: {warehouse_validation.get('all_measures_null_rows', 0)}"
        )
        st.dataframe(
            pd.DataFrame([
                {"Table": table, "Rows": count}
                for table, count in sorted(staging_counts.items())
            ]),
            width="stretch",
            hide_index=True,
        )
        connection = sqlite3.connect(warehouse_path)
        try:
            staging_preview = pd.read_sql_query(
                "SELECT * FROM staging_historical_kdd_dataset ORDER BY country_code, year LIMIT 100",
                connection,
            )
            fact_preview = pd.read_sql_query(
                "SELECT * FROM fact_economic_indicators ORDER BY \"Country Code\", Year LIMIT 100",
                connection,
            )
        finally:
            connection.close()
        st.markdown("### Staging preview (first 100 rows)")
        st.dataframe(staging_preview, width="stretch", hide_index=True)
        st.markdown("### Warehouse fact preview (first 100 rows)")
        st.dataframe(fact_preview, width="stretch", hide_index=True)
        st.caption(
            "Warehouse preserves all uploaded source entities in staging tables and preserves missing measure values as NULL in fact_economic_indicators. "
            "The warehouse file is generated from this execution only."
        )
        st.download_button("Download warehouse SQLite database", data=warehouse_path.read_bytes(), file_name="business_warehouse.db", mime="application/x-sqlite3", key="download_warehouse_db")

    with mart_tab:
        st.markdown("## Economic Analysis Data Mart")
        mart_validation = validation.get("mart", {})
        mart_fact_rows = mart_validation.get("fact_rows", 0)
        metric_columns = st.columns(4)
        metric_columns[0].metric("Mart fact rows", f"{mart_fact_rows:,}")
        metric_columns[1].metric("Country view rows", f"{mart_validation.get('country_view_rows', 0):,}")
        metric_columns[2].metric("Aggregate view rows", f"{mart_validation.get('aggregate_view_rows', 0):,}")
        metric_columns[3].metric("Coverage", f"{mart_validation.get('year_min')}–{mart_validation.get('year_max')}")
        st.caption(
            f"Duplicate fact keys: {mart_validation.get('duplicate_fact_keys', 0)} · "
            f"Foreign-key violations: {mart_validation.get('foreign_key_violations', 0)} · "
            f"All-null measure rows: {mart_validation.get('all_measures_null_rows', 0)} · "
            f"Missing preserved as NULL: {mart_validation.get('missing_preserved')}"
        )
        st.dataframe(
            pd.DataFrame([
                {"Table / view": "Dim_Country", "Rows": mart_validation.get("row_counts", {}).get("Dim_Country", 0)},
                {"Table / view": "Dim_Year", "Rows": mart_validation.get("row_counts", {}).get("Dim_Year", 0)},
                {"Table / view": "Fact_Economic_Indicators", "Rows": mart_validation.get("row_counts", {}).get("Fact_Economic_Indicators", 0)},
                {"Table / view": "VW_Country_Economic_Indicators", "Rows": mart_validation.get("country_view_rows", 0)},
                {"Table / view": "VW_Regional_Economic_Indicators", "Rows": mart_validation.get("aggregate_view_rows", 0)},
            ]),
            width="stretch",
            hide_index=True,
        )
        entity_types = mart_validation.get("country_entity_types", {})
        st.caption(
            "Entity classification in Dim_Country: "
            + ", ".join(f"{key}={value}" for key, value in entity_types.items())
            + ". Country views exclude aggregate entities; aggregate view retains them separately."
        )
        queries = _mart_query_options()
        query_name = st.selectbox("Analytical query", list(queries.keys()), key="kdd_mart_query")
        connection = sqlite3.connect(mart_path)
        try:
            query_frame = pd.read_sql_query(queries[query_name], connection)
            dim_country = pd.read_sql_query(
                "SELECT Entity_Type, COUNT(*) AS Entities FROM Dim_Country GROUP BY Entity_Type ORDER BY Entity_Type",
                connection,
            )
        finally:
            connection.close()
        st.markdown(f"### {query_name}")
        st.dataframe(query_frame, width="stretch", hide_index=True)
        with st.expander("Dimension summary"):
            st.dataframe(dim_country, width="stretch", hide_index=True)
        st.caption(
            "The mart uses a separate SQLite database with primary keys, foreign keys, integrity constraints, and views populated from the current integrated execution table. "
            "Missing values remain NULL and are not converted to zero."
        )
        st.download_button("Download Economic Analysis Mart SQLite database", data=mart_path.read_bytes(), file_name="economic_analysis_mart.db", mime="application/x-sqlite3", key="download_mart_db")


# ============================================================
# CLASSIFICATION
# ============================================================

def render_classification():
    page_header(
        "Saved model inference",
        "Classification Evaluation",
        "Saved reference preprocessing pipeline and fitted classification models evaluated on the uploaded historical panel without retraining.",
    )
    if not _results_ready():
        _render_locked_page("Saved model inference", "Classification Evaluation", "Classification metrics, predictions, and feature importances are shown only after a successful upload-driven execution.")
        return
    results = st.session_state.kdd_results
    classification = results["classification"]
    info = classification["info"]
    metrics = classification["metrics"]
    metrics_frame = classification["metrics_frame"]
    selected_model = info["selected_model"]
    selected_label = info["selected_model_label"]
    selected_val = metrics[selected_model]["validation"]
    selected_test = metrics[selected_model]["test"]

    info_callout(
        "Saved models reused for inference only",
        f"The saved preprocessing pipeline and fitted models were loaded read-only and applied to the uploaded panel's eight documented lagged predictors. "
        f"No model training or fitting occurred during this execution (model_retrained={info['model_retrained']}). "
        f"Reference-selected model: <strong>{html.escape(selected_label)}</strong>.",
        tone="teal",
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("Selected model", selected_label)
    metric_columns[1].metric("Validation macro F1", fmt4(selected_val["macro_f1"]))
    metric_columns[2].metric("Test macro F1", fmt4(selected_test["macro_f1"]))
    metric_columns[3].metric("Test accuracy", fmt4(selected_test["accuracy"]))
    metric_columns[4].metric("Test balanced accuracy", fmt4(selected_test["balanced_accuracy"]))
    st.caption(
        f"Chronological split sizes: train {info['split_sizes']['train']:,}, validation {info['split_sizes']['validation']:,}, test {info['split_sizes']['test']:,}. "
        f"Majority baseline learned from current training split: {info['majority_baseline']['majority_class_label']}."
    )

    st.markdown("## Model comparison")
    comparison_columns = [
        "model_label", "split_label", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "zero_negative_precision", "zero_negative_recall", "positive_precision", "positive_recall",
    ]
    comparison = metrics_frame[comparison_columns].copy()
    comparison = comparison.rename(columns={
        "model_label": "Model",
        "split_label": "Split",
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1",
        "zero_negative_precision": "Zero/Neg precision",
        "zero_negative_recall": "Zero/Neg recall",
        "positive_precision": "Positive precision",
        "positive_recall": "Positive recall",
    })
    for column in comparison.columns[2:]:
        comparison[column] = comparison[column].astype(float).round(4)
    split_order = {"Training": 0, "Validation": 1, "Test": 2}
    model_order = {"Majority baseline": 0, "Decision Tree": 1, "Random Forest": 2}
    comparison["_split"] = comparison["Split"].map(split_order).fillna(9)
    comparison["_model"] = comparison["Model"].map(model_order).fillna(9)
    comparison = comparison.sort_values(["_split", "_model"]).drop(columns=["_split", "_model"]).reset_index(drop=True)
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption(
        "Metrics are computed from predictions of the saved models on the uploaded panel's chronological splits. "
        "The majority baseline is recomputed from the current uploaded training split for comparison."
    )

    st.markdown("## Confusion matrices and classification reports")
    model_choice = st.selectbox(
        "Model to inspect",
        ["decision_tree", "random_forest"],
        index=0 if selected_model == "decision_tree" else 1,
        format_func=lambda value: MODEL_LABELS.get(value, value),
        key="kdd_classification_model_choice",
    )
    figure_columns = st.columns(2)
    for column, split in zip(figure_columns, ["validation", "test"]):
        block = metrics[model_choice][split]
        matrix = block["confusion_matrix"]["matrix"]
        labels = block["confusion_matrix"]["labels"]
        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=labels,
                y=labels,
                text=[[str(value) for value in row] for row in matrix],
                texttemplate="%{text}",
                colorscale=[[0.0, "#F9F8FD"], [0.5, "#B9A6E3"], [1.0, "#5B3FA3"]],
                showscale=False,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig.update_layout(title=f"{MODEL_LABELS[model_choice]} confusion matrix · {SPLIT_LABELS[split]}")
        style_plot(fig, height=360, legend=False)
        fig.update_xaxes(title_text="Predicted label")
        fig.update_yaxes(title_text="Actual label", autorange="reversed")
        with column:
            show_plot(fig)
    report_columns = st.columns(2)
    for column, split in zip(report_columns, ["validation", "test"]):
        with column:
            with st.expander(f"{MODEL_LABELS[model_choice]} classification report · {SPLIT_LABELS[split]}", expanded=False):
                st.code(metrics[model_choice][split]["classification_report_text"], language="text")

    st.markdown("## Predictions from the current uploaded panel")
    prediction_split = st.selectbox(
        "Prediction split",
        ["train", "validation", "test"],
        index=2,
        format_func=lambda value: SPLIT_LABELS.get(value, value),
        key="kdd_prediction_split",
    )
    predictions = classification["predictions"][prediction_split].copy()
    prediction_filter = st.selectbox(
        "Actual class filter",
        ["All", "Zero/Negative Growth", "Positive Growth"],
        key="kdd_prediction_class_filter",
    )
    if prediction_filter != "All":
        predictions = predictions.loc[predictions["actual_label"] == prediction_filter].reset_index(drop=True)
    st.dataframe(predictions.head(200), width="stretch", hide_index=True)
    st.caption(
        f"Showing up to 200 of {len(predictions):,} filtered {SPLIT_LABELS[prediction_split].lower()} predictions; "
        "download the full current split below. These are model-based predictions, distinct from descriptive association rules."
    )
    st.download_button(
        "Download filtered predictions (CSV)",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{prediction_split}_{results['execution_id']}.csv",
        mime="text/csv",
        key="download_filtered_predictions",
    )

    st.markdown("## Feature importance (read from saved fitted models)")
    fi_model = st.selectbox(
        "Feature importance model",
        ["decision_tree", "random_forest"],
        index=0,
        format_func=lambda value: MODEL_LABELS.get(value, value),
        key="kdd_feature_importance_model",
    )
    fi_frame = classification["feature_importance"][fi_model].copy()
    fi_display = fi_frame[["rank", "feature", "base_feature", "feature_kind", "importance", "explanation"]].copy()
    fi_display["importance"] = fi_display["importance"].astype(float).round(6)
    graph_frame = fi_frame.head(12).iloc[::-1].copy()
    graph_frame["label"] = graph_frame["feature"].apply(display_feature_name)
    fig = go.Figure(
        data=go.Bar(
            x=graph_frame["importance"],
            y=graph_frame["label"],
            orientation="h",
            marker_color="#5B3FA3",
            hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(title=f"Top feature importances · {MODEL_LABELS[fi_model]}")
    style_plot(fig, height=420, legend=False)
    fig.update_xaxes(title_text="Importance", showgrid=True, gridcolor="#ECE9F6")
    fig.update_yaxes(title_text="", automargin=True)
    show_plot(fig)
    st.dataframe(fi_display, width="stretch", hide_index=True)
    st.caption(info["feature_importance_notes"])
    st.caption(
        "Prediction models use the uploaded panel's eight raw lagged features transformed by the saved training-only pipeline; "
        "association rules on the Association Rules page are descriptive patterns mined separately from complete-case uploaded rows."
    )


# ============================================================
# ASSOCIATION RULES
# ============================================================

def render_association():
    page_header(
        "Fresh Apriori execution",
        "Association Rules",
        "Frequent itemsets and outcome-consequent association rules mined from the uploaded historical panel during the current execution.",
    )
    if not _results_ready():
        _render_locked_page("Fresh Apriori execution", "Association Rules", "Association rules are mined fresh from the uploaded datasets only after a successful processing run.")
        return
    results = st.session_state.kdd_results
    association = results["association"]
    report = association["report"]
    rules = association["filtered_rules"]
    config = association["config"]
    info_callout(
        "Apriori executed on the uploaded data",
        f"Rules were generated in this execution from {report['dataset']['analysis_rows']:,} complete-case rows using "
        f"min support {config['min_support']}, min confidence {config['min_confidence']}, and min lift {config['min_lift']} "
        f"(mlxtend {config['library']['mlxtend']}). Saved development-time rules were not loaded "
        f"(saved_reference_rules_loaded={config['saved_reference_rules_loaded']}).",
        tone="teal",
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("Complete-case rows", f"{report['dataset']['analysis_rows']:,}")
    metric_columns[1].metric("Frequent itemsets", f"{report['counts']['frequent_itemsets']:,}")
    metric_columns[2].metric("Generated rules", f"{report['counts']['generated_rules']:,}")
    metric_columns[3].metric("Outcome-consequent rules", f"{report['counts']['outcome_consequent_rules']:,}")
    metric_columns[4].metric("Filtered ranked rules", f"{report['counts']['filtered_ranked_rules']:,}")
    st.caption(
        f"Complete-case retention: {report['dataset']['analysis_rows']:,} of {report['dataset']['raw_rows']:,} rows "
        f"({report['dataset']['analysis_rows'] / report['dataset']['raw_rows'] * 100:.2f}%), "
        f"{report['dataset']['analysis_countries']} countries, {report['dataset']['year_min']}–{report['dataset']['year_max']}. "
        f"Excluded rows: {report['dataset']['excluded_rows']:,} ({report['dataset']['excluded_pct']:.2f}%)."
    )

    st.markdown("## Discretization and thresholds")
    threshold_rows = []
    for name, threshold in association["thresholds"].items():
        if threshold.get("kind") == "zero_boundary_plus_positive_median":
            cutoff = threshold.get("low_positive_max")
            boundary = threshold.get("negative_zero_max", 0.0)
            rule_text = f"≤ {boundary:.4f}: Negative/Zero; ({boundary:.4f}, {cutoff:.4f}]: Low Positive; > {cutoff:.4f}: High Positive"
        else:
            low = threshold.get("low_max_inclusive")
            medium = threshold.get("medium_max_inclusive")
            rule_text = f"≤ {low:.4f}: Low; ({low:.4f}, {medium:.4f}]: Medium; > {medium:.4f}: High"
        counts = threshold.get("category_counts", {})
        threshold_rows.append({
            "Variable": name,
            "Column": threshold.get("column"),
            "Discretization": threshold.get("kind"),
            "Cutoffs / rule": rule_text,
            "Category counts": ", ".join(f"{key}={value}" for key, value in counts.items()),
        })
    st.dataframe(pd.DataFrame(threshold_rows), width="stretch", hide_index=True)

    st.markdown("## Top rules by outcome")
    top_rules = association["top_rules"].copy()
    outcome_items = list(rules["outcome"].dropna().unique())
    for outcome_item in outcome_items:
        subset = top_rules.loc[top_rules["outcome"] == outcome_item].sort_values("rank_within_outcome").head(5)
        if subset.empty:
            continue
        st.markdown(f"### {outcome_label(outcome_item)}")
        display = subset[["rank_within_outcome", "antecedents", "consequents", "support", "confidence", "lift", "n_observations"]].copy()
        display["support"] = (display["support"].astype(float) * 100).round(2)
        display["confidence"] = (display["confidence"].astype(float) * 100).round(2)
        display["lift"] = display["lift"].astype(float).round(4)
        display = display.rename(columns={
            "rank_within_outcome": "Rank",
            "antecedents": "Antecedents",
            "consequents": "Consequents",
            "support": "Support %",
            "confidence": "Confidence %",
            "lift": "Lift",
            "n_observations": "N observations",
        })
        st.dataframe(display, width="stretch", hide_index=True)

    st.markdown("## Filtered and ranked rules")
    filter_columns = st.columns(3)
    with filter_columns[0]:
        outcome_filter = st.selectbox(
            "Growth outcome",
            ["All outcomes"] + outcome_items,
            format_func=lambda value: "All outcomes" if value == "All outcomes" else outcome_label(value),
            key="kdd_assoc_outcome_filter",
        )
    with filter_columns[1]:
        min_lift_value = float(rules["lift"].min()) if len(rules) else float(config["min_lift"])
        max_lift_value = float(rules["lift"].max()) if len(rules) else float(config["min_lift"])
        lift_threshold = st.slider(
            "Minimum lift",
            min_value=round(min_lift_value, 3),
            max_value=round(max_lift_value, 3),
            value=round(min_lift_value, 3),
            step=0.01,
            key="kdd_assoc_lift_filter",
        )
    with filter_columns[2]:
        search_text = st.text_input("Search antecedents or consequents", value="", key="kdd_assoc_search")
    filtered = rules.copy()
    if outcome_filter != "All outcomes":
        filtered = filtered.loc[filtered["outcome"] == outcome_filter]
    filtered = filtered.loc[filtered["lift"].astype(float) >= float(lift_threshold)]
    if search_text.strip():
        needle = search_text.strip().lower()
        mask = (
            filtered["antecedents"].astype(str).str.lower().str.contains(needle, regex=False)
            | filtered["consequents"].astype(str).str.lower().str.contains(needle, regex=False)
        )
        filtered = filtered.loc[mask]
    filtered = filtered.sort_values("rank_overall").reset_index(drop=True)
    st.caption(f"Showing {len(filtered):,} of {len(rules):,} filtered ranked rules.")
    display_columns = [
        "rank_overall", "rank_within_outcome", "outcome", "antecedents", "consequents",
        "support", "confidence", "lift", "n_observations", "antecedent_length",
    ]
    if len(filtered):
        display = filtered[[column for column in display_columns if column in filtered.columns]].copy()
        display["outcome"] = display["outcome"].apply(outcome_label)
        display["support"] = (display["support"].astype(float) * 100).round(2)
        display["confidence"] = (display["confidence"].astype(float) * 100).round(2)
        display["lift"] = display["lift"].astype(float).round(4)
        display = display.rename(columns={
            "rank_overall": "Rank",
            "rank_within_outcome": "Rank in outcome",
            "outcome": "Outcome",
            "antecedents": "Antecedents",
            "consequents": "Consequents",
            "support": "Support %",
            "confidence": "Confidence %",
            "lift": "Lift",
            "n_observations": "N observations",
            "antecedent_length": "Antecedent length",
        })
        st.dataframe(display, width="stretch", hide_index=True)
    else:
        st.info("No filtered rules match the current filter settings.")
    st.download_button(
        "Download all filtered ranked rules (CSV)",
        data=rules.to_csv(index=False).encode("utf-8"),
        file_name=f"filtered_ranked_rules_{results['execution_id']}.csv",
        mime="text/csv",
        key="download_assoc_rules",
    )

    st.markdown("## Dominance, sensitivity, and missingness diagnostics")
    dominance = association["dominance"]
    dominance_summary = report["dominance_summary"]
    dominance_columns = st.columns(4)
    dominance_columns[0].metric("Rules analyzed", f"{dominance_summary['rules_analyzed']:,}")
    dominance_columns[1].metric("Max top-country share", fmt_pct(dominance_summary["max_top_country_share"]))
    dominance_columns[2].metric("Max top-decade share", fmt_pct(dominance_summary["max_top_decade_share"]))
    dominance_columns[3].metric("Max top-year share", fmt_pct(dominance_summary["max_top_year_share"]))
    st.caption(
        f"Rules with top-country share > 20%: {dominance_summary['rules_with_top_country_share_over_20pct']} · "
        f"Rules with top-decade share > 50%: {dominance_summary['rules_with_top_decade_share_over_50pct']}"
    )
    with st.expander("Rule dominance details", expanded=False):
        st.dataframe(dominance, width="stretch", hide_index=True)
    with st.expander("Threshold sensitivity", expanded=False):
        st.dataframe(association["sensitivity"], width="stretch", hide_index=True)
    with st.expander("Missingness audit for association inputs", expanded=False):
        st.dataframe(association["missingness"], width="stretch", hide_index=True)

    st.markdown("## Transaction data preview")
    transactions = association["transactions"]
    st.dataframe(transactions.head(100), width="stretch", hide_index=True)
    st.caption(
        f"Showing first 100 of {len(transactions):,} complete-case transactions; each row has "
        f"{len(association['item_order'])} one-hot items across five indicators plus the outcome. "
        "Association rules are descriptive patterns and do not establish causation."
    )
    verification = report.get("verification", {})
    st.caption(
        f"Execution verification: fresh mining={verification.get('executed_on_uploaded_data')}, "
        f"saved reference rules loaded={verification.get('saved_reference_rules_loaded')}, "
        f"metrics max abs error={verification.get('filtered_metrics_max_abs_error')}, "
        f"N observations exact match={verification.get('n_observations_exact_match')}."
    )


# ============================================================
# INTERPRETATION AND EVALUATION
# ============================================================

def render_interpretation():
    page_header(
        "KDD stage 5",
        "Interpretation and Evaluation",
        "Findings, limitations, and implications derived dynamically from the current successful execution's data-quality, classification, and association outputs.",
    )
    if not _results_ready():
        _render_locked_page("KDD stage 5", "Interpretation and Evaluation", "Interpretation and evaluation findings are generated only from a current successful execution.")
        return
    results = st.session_state.kdd_results
    interpretation = results["interpretation"]
    st.caption(f"Generated from execution {results['execution_id']} ({results['completed_at']}).")

    classification = results["classification"]
    association = results["association"]
    selected_model = classification["info"]["selected_model"]
    selected_label = classification["info"]["selected_model_label"]
    selected_val = classification["metrics"][selected_model]["validation"]
    selected_test = classification["metrics"][selected_model]["test"]

    st.markdown("## Evaluation and interpretation visual summary")
    st.caption("Charts are computed from the current execution outputs only; they summarize the generated findings and do not add new analytical results.")

    evaluation_columns = st.columns(2)
    with evaluation_columns[0]:
        metric_names = ["Accuracy", "Balanced accuracy", "Macro F1", "Zero/Negative recall"]
        validation_values = [
            selected_val["accuracy"],
            selected_val["balanced_accuracy"],
            selected_val["macro_f1"],
            selected_val["zero_negative_growth"]["recall"],
        ]
        test_values = [
            selected_test["accuracy"],
            selected_test["balanced_accuracy"],
            selected_test["macro_f1"],
            selected_test["zero_negative_growth"]["recall"],
        ]
        fig = go.Figure(
            data=[
                go.Bar(
                    name="Validation",
                    x=metric_names,
                    y=validation_values,
                    marker_color="#2563EB",
                    text=[f"{value:.3f}" for value in validation_values],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x}<br>Validation: %{y:.4f}<extra></extra>",
                ),
                go.Bar(
                    name="Test",
                    x=metric_names,
                    y=test_values,
                    marker_color="#5B3FA3",
                    text=[f"{value:.3f}" for value in test_values],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x}<br>Test: %{y:.4f}<extra></extra>",
                ),
            ]
        )
        fig.update_layout(
            title=f"Selected classifier · validation vs test · {selected_label}",
            barmode="group",
            bargap=0.25,
            bargroupgap=0.08,
        )
        style_plot(fig, height=370, legend=True)
        fig.update_yaxes(title_text="Score", range=[0, 1.12], tickformat=".2f")
        fig.update_xaxes(title_text="")
        show_plot(fig)
        st.caption("Validation and test scores are inferred from the saved model on the uploaded historical panel's chronological splits.")

    with evaluation_columns[1]:
        model_order_chart = ["baseline_majority", "decision_tree", "random_forest"]
        model_labels_chart = [MODEL_LABELS.get(model, model) for model in model_order_chart]
        model_test_blocks = [classification["metrics"][model]["test"] for model in model_order_chart]
        comparison_metrics = [
            ("Accuracy", "accuracy", "#94A3B8"),
            ("Balanced accuracy", "balanced_accuracy", "#D97706"),
            ("Macro F1", "macro_f1", "#5B3FA3"),
        ]
        fig = go.Figure()
        for metric_label, metric_key, color in comparison_metrics:
            values = [block[metric_key] for block in model_test_blocks]
            fig.add_trace(
                go.Bar(
                    name=metric_label,
                    x=model_labels_chart,
                    y=values,
                    marker_color=color,
                    hovertemplate="%{x}<br>" + metric_label + ": %{y:.4f}<extra></extra>",
                )
            )
        fig.update_layout(title="Test-split model comparison", barmode="group", bargap=0.25, bargroupgap=0.08)
        style_plot(fig, height=370, legend=True)
        fig.update_yaxes(title_text="Score", range=[0, 1.12], tickformat=".2f")
        fig.update_xaxes(title_text="")
        show_plot(fig)
        st.caption("Higher balanced accuracy and macro F1 indicate stronger minority-class performance than the majority baseline.")

    pattern_columns = st.columns(2)
    with pattern_columns[0]:
        quality = results["preparation"]["quality"]
        raw_rows = int(quality["raw_rows"])
        usable_rows = int(quality["usable_rows"])
        association_rows = int(association["report"]["dataset"]["analysis_rows"])
        coverage_labels = ["Complete-case association rows", "Usable historical rows", "Historical raw rows"]
        coverage_values = [association_rows, usable_rows, raw_rows]
        coverage_colors = ["#B45309", "#5B3FA3", "#2563EB"]
        coverage_pct = [value / raw_rows * 100 if raw_rows else 0 for value in coverage_values]
        fig = go.Figure(
            data=go.Bar(
                x=coverage_values,
                y=coverage_labels,
                orientation="h",
                marker_color=coverage_colors,
                text=[f"{value:,} ({pct:.1f}%)" for value, pct in zip(coverage_values, coverage_pct)],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>Rows: %{x:,}<extra></extra>",
            )
        )
        fig.update_layout(title="Historical row retention across analytical stages")
        style_plot(fig, height=370, legend=False)
        fig.update_xaxes(title_text="Rows", range=[0, raw_rows * 1.28])
        fig.update_yaxes(title_text="")
        show_plot(fig)
        st.caption(
            f"Association mining uses {association_rows:,} complete-case rows ({association_rows / raw_rows * 100:.1f}% of raw rows), "
            "while classification uses the usable historical panel; outlier-flagged rows remain retained."
        )

    with pattern_columns[1]:
        feature_frame = classification["feature_importance"].get(selected_model)
        if feature_frame is not None and len(feature_frame):
            feature_chart = feature_frame.copy()
            feature_chart["importance"] = feature_chart["importance"].astype(float)
            nonzero_features = feature_chart.loc[feature_chart["importance"] > 0].sort_values("importance", ascending=False)
            feature_chart = (nonzero_features if len(nonzero_features) else feature_chart.sort_values("importance", ascending=False)).head(8).iloc[::-1]
            feature_labels = [display_feature_name(value) for value in feature_chart["feature"]]
            feature_colors = [
                "#B45309" if str(kind) == "missingness_indicator" else "#5B3FA3"
                for kind in feature_chart["feature_kind"]
            ]
            feature_custom = [
                [str(base), str(kind), str(explanation)]
                for base, kind, explanation in zip(
                    feature_chart["base_feature"],
                    feature_chart["feature_kind"],
                    feature_chart.get("explanation", [""] * len(feature_chart)),
                )
            ]
            fig = go.Figure(
                data=go.Bar(
                    x=feature_chart["importance"],
                    y=feature_labels,
                    orientation="h",
                    marker_color=feature_colors,
                    text=[f"{value:.3f}" for value in feature_chart["importance"]],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=feature_custom,
                    hovertemplate="%{y}<br>Importance: %{x:.4f}<br>Base feature: %{customdata[0]}<br>Kind: %{customdata[1]}<extra></extra>",
                )
            )
            fig.update_layout(title=f"Feature drivers · {selected_label}")
            style_plot(fig, height=370, legend=False)
            max_importance = float(feature_chart["importance"].max()) if len(feature_chart) else 1.0
            fig.update_xaxes(title_text="Importance", showgrid=True, gridcolor="#ECE9F6", range=[0, max(max_importance * 1.28, 0.05)])
            fig.update_yaxes(title_text="", automargin=True)
            show_plot(fig)
            st.caption("Violet = economic feature; amber = missingness indicator. Zero-importance features are omitted from this chart.")
        else:
            st.info("Feature importance is unavailable for the selected model.")

    st.markdown("## Association-rule interpretation visuals")
    association_columns = st.columns([0.85, 1.35])
    with association_columns[0]:
        filtered_rules = association["filtered_rules"]
        outcome_order = ["Negative/Zero", "Low Positive", "High Positive"]
        outcome_counts = filtered_rules["outcome"].astype(str).value_counts()
        outcome_series = [(outcome, int(outcome_counts.get(outcome, 0))) for outcome in outcome_order if outcome_counts.get(outcome, 0) > 0]
        if outcome_series:
            donut_labels = [OUTCOME_LABELS.get(outcome, outcome) for outcome, _ in outcome_series]
            donut_values = [count for _, count in outcome_series]
            donut_colors = [OUTCOME_COLORS.get(label, "#5B3FA3") for label in donut_labels]
            fig = go.Figure(
                data=go.Pie(
                    labels=donut_labels,
                    values=donut_values,
                    hole=0.58,
                    sort=False,
                    marker=dict(colors=donut_colors, line=dict(color="#FFFFFF", width=2)),
                    textinfo="value+percent",
                    hovertemplate="%{label}<br>Rules: %{value}<br>Share: %{percent}<extra></extra>",
                )
            )
            total_rules = int(sum(donut_values))
            fig.update_layout(
                title="Filtered rules by outcome category",
                annotations=[
                    dict(
                        text=f"{total_rules}<br>filtered rules",
                        x=0.5,
                        y=0.5,
                        xref="paper",
                        yref="paper",
                        showarrow=False,
                        font=dict(size=15, color="#231F3D"),
                    )
                ],
            )
            style_plot(fig, height=390, legend=True)
            fig.update_layout(legend=dict(orientation="h", y=-0.04, x=0.5, xanchor="center"))
            show_plot(fig)
            st.caption("Outcome labels are the consequents retained after support, confidence, lift, and outcome filtering.")
        else:
            st.info("No filtered association rules are available for the current execution.")

    with association_columns[1]:
        top_rules = association["top_rules"].sort_values("rank_overall").head(8).iloc[::-1].copy()
        if len(top_rules):
            def short_antecedent(text, limit=52):
                cleaned = str(text).replace("_", " ").replace("=", ": ").replace(" & ", " + ")
                return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"

            rule_labels = []
            rule_colors = []
            rule_customdata = []
            for _, row in top_rules.iterrows():
                label = outcome_label(row["outcome"])
                rule_labels.append(
                    f"#{int(row['rank_overall'])} · {label}<br>{short_antecedent(row['antecedents'])}"
                )
                rule_colors.append(OUTCOME_COLORS.get(label, "#5B3FA3"))
                rule_customdata.append([
                    int(row["rank_overall"]),
                    str(row["antecedents"]),
                    str(row["consequents"]),
                    f"{float(row['support']) * 100:.2f}%",
                    f"{float(row['confidence']) * 100:.2f}%",
                    f"{float(row['lift']):.3f}",
                ])
            lifts = top_rules["lift"].astype(float).tolist()
            fig = go.Figure(
                data=go.Bar(
                    x=lifts,
                    y=rule_labels,
                    orientation="h",
                    marker_color=rule_colors,
                    text=[f"{value:.2f}" for value in lifts],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=rule_customdata,
                    hovertemplate=(
                        "Rank %{customdata[0]}<br>"
                        "Antecedents: %{customdata[1]}<br>"
                        "Consequent: %{customdata[2]}<br>"
                        "Support: %{customdata[3]} · Confidence: %{customdata[4]}<br>"
                        "Lift: %{customdata[5]}<extra></extra>"
                    ),
                )
            )
            fig.update_layout(title="Top filtered rules by lift")
            style_plot(fig, height=440, legend=False)
            max_lift = max(lifts) if lifts else 1.0
            fig.update_xaxes(title_text="Lift", range=[0, max_lift * 1.20])
            fig.update_yaxes(title_text="", automargin=True)
            show_plot(fig)
            st.caption("Bars show the highest-ranked filtered rules from the current Apriori run; color reflects the outcome category.")
        else:
            st.info("No ranked association rules are available for the current execution.")

    st.markdown("## Generated findings")
    summary_card("Data quality and preprocessing findings", interpretation["data_quality_findings"])
    summary_card("Classification evaluation and feature interpretation", interpretation["classification_findings"])
    summary_card("Association-rule patterns", interpretation["association_findings"])
    summary_card("Limitations, biases, and potential issues", interpretation["limitations"])
    summary_card("Business and economic implications", interpretation["business_implications"])

    st.markdown("## Supporting current-execution evidence")
    test_metrics = classification["metrics"][selected_model]["test"]
    fixture_columns = st.columns(2)
    with fixture_columns[0]:
        st.markdown("### Selected classifier test snapshot")
        st.dataframe(
            pd.DataFrame([
                {"Metric": "Accuracy", "Value": fmt4(test_metrics["accuracy"])},
                {"Metric": "Balanced accuracy", "Value": fmt4(test_metrics["balanced_accuracy"])},
                {"Metric": "Macro F1", "Value": fmt4(test_metrics["macro_f1"])},
                {"Metric": "Zero/Negative recall", "Value": fmt4(test_metrics["zero_negative_growth"]["recall"])},
                {"Metric": "Positive recall", "Value": fmt4(test_metrics["positive_growth"]["recall"])},
            ]),
            width="stretch",
            hide_index=True,
        )
        st.caption(f"Model: {classification['info']['selected_model_label']} (saved reference model, inference only).")
    with fixture_columns[1]:
        st.markdown("### Top association rules")
        top = association["top_rules"].sort_values("rank_overall").head(10)
        top_display = top[["rank_overall", "outcome", "antecedents", "consequents", "support", "confidence", "lift"]].copy()
        top_display["outcome"] = top_display["outcome"].apply(outcome_label)
        top_display["support"] = (top_display["support"].astype(float) * 100).round(2)
        top_display["confidence"] = (top_display["confidence"].astype(float) * 100).round(2)
        top_display["lift"] = top_display["lift"].astype(float).round(3)
        st.dataframe(top_display, width="stretch", hide_index=True)
        st.caption(f"Top {len(top_display)} filtered rules from the current Apriori execution.")
    st.caption(
        "All findings above are generated from the current uploaded datasets and execution outputs; they are not hardcoded development-time results."
    )


# ============================================================
# PAGE ROUTING
# ============================================================

if selected_page == "Executive Overview":
    render_overview()
elif selected_page == "Data Preparation":
    render_data_preparation()
elif selected_page == "Uploaded Data KDD":
    render_uploaded_kdd()
elif selected_page == "Warehouse & Data Mart":
    render_warehouse_mart()
elif selected_page == "Classification":
    render_classification()
elif selected_page == "Association Rules":
    render_association()
elif selected_page == "Interpretation & Evaluation":
    render_interpretation()

st.divider()
st.caption(
    "Economic Analytics Dashboard | Upload-driven KDD workflow | Results remain empty until the three official datasets are validated and processing succeeds."
)
