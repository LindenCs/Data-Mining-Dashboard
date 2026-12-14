import streamlit as st
import pandas as pd
import numpy as np
import csv
import io
import re
import os
import sqlite3

# ============================================================
# CONFIGURATION
# ============================================================

YEAR_START = 2019
YEAR_END = 2025

st.set_page_config(
    page_title="Business Data Mining Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { max-width: 1450px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #172554; font-weight: 650; }
    [data-testid="stMetric"] { background: #F8FAFC; border: 1px solid #E2E8F0; padding: 15px 17px; border-radius: 10px; }
    [data-testid="stMetricLabel"] { color: #64748B; }
    [data-testid="stMetricValue"] { color: #0F172A; }
    [data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 8px; }
    .stButton > button, .stDownloadButton > button { border-radius: 8px; min-height: 40px; font-weight: 600; }
    div[data-testid="stTabs"] button { font-weight: 600; }
    section[data-testid="stSidebar"] { border-right: 1px solid #E2E8F0; }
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


def indicator_name(filename, df):
    name = filename.lower()
    if "gdp" in name:
        return "GDP Growth"
    if "inflation" in name:
        return "Inflation"
    if "credit" in name:
        return "Private Sector Credit"
    if "Indicator Name" in df.columns:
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
    before = int(result[columns].isna().sum().sum()) if columns else 0
    rows_before = len(result)
    skipped = []

    if method == "Remove Rows":
        result = result.dropna(subset=columns) if columns else result
    else:
        for column in columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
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
                result[column] = result[column].fillna(fill_value)
            else:
                skipped.append(column)

    after = int(result[columns].isna().sum().sum()) if columns else 0
    return result, {
        "indicator_missing_before": before,
        "indicator_missing_after": after,
        "indicator_missing_filled": before - after,
        "rows_before": rows_before,
        "rows_after": len(result),
        "rows_removed": rows_before - len(result),
        "skipped_columns": skipped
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
            "unique_rows_with_outliers": 0,
            "rows_removed": 0,
            "by_column": {}
        }

    by_column = {column: int(mask.sum()) for column, mask in masks.items()}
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
        "outlier_cells": int(sum(by_column.values())),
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

def save_warehouse(datasets, integrated):
    os.makedirs("database", exist_ok=True)
    path = os.path.abspath(os.path.join("database", "business_warehouse.db"))
    with sqlite3.connect(path) as connection:
        for filename, frame in datasets.items():
            table = re.sub(r"\W+", "_", os.path.splitext(filename)[0].lower()).strip("_")
            frame.to_sql("staging_" + table, connection, if_exists="replace", index=False)

        dim_country = integrated[["Country Code", "Country Name"]].drop_duplicates()
        dim_year = integrated[["Year"]].drop_duplicates().sort_values("Year")
        dim_country.to_sql("dim_country", connection, if_exists="replace", index=False)
        dim_year.to_sql("dim_year", connection, if_exists="replace", index=False)
        fact = integrated.drop(columns=["Country Name"])
        fact.to_sql("fact_economic_indicators", connection, if_exists="replace", index=False)
    return path

# ============================================================
# SESSION STATE
# ============================================================

state_defaults = {
    "raw_datasets": {},
    "processed_datasets": {},
    "upload_signature": None,
    "pipeline_report": {},
    "pipeline_complete": False,
    "balanced_dataset": None,
    "warehouse_path": None,
}
for key, default in state_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# HEADER AND UPLOAD
# ============================================================

st.title("Business Data Mining Dashboard")
st.caption("Business and economic data exploration, preprocessing, quality review, and data warehousing.")

with st.sidebar:
    st.title("Navigation")
    st.markdown("""
    **Project workflow**
    1. Upload datasets
    2. Explore data
    3. Run preprocessing
    4. Review data quality
    5. Balance classes
    6. Store data warehouse
    """)
    st.divider()
    st.caption(f"Integration period: {YEAR_START}-{YEAR_END}")

st.header("Dataset Upload")
st.write("Upload the three World Bank indicator CSV files.")
uploaded_files = st.file_uploader(
    "Select three CSV datasets", type=["csv"], accept_multiple_files=True, key="dataset_upload"
)

if uploaded_files:
    signature = tuple((file.name, file.size) for file in uploaded_files)
    if signature != st.session_state.upload_signature:
        loaded = {}
        for file in uploaded_files:
            try:
                loaded[file.name] = read_dataset(file)
            except Exception as error:
                st.error(f"Could not read {file.name}: {error}")
        st.session_state.raw_datasets = loaded
        st.session_state.processed_datasets = {name: frame.copy() for name, frame in loaded.items()}
        st.session_state.upload_signature = signature
        st.session_state.pipeline_report = {}
        st.session_state.pipeline_complete = False
        st.session_state.balanced_dataset = None
        st.session_state.warehouse_path = None

raw_datasets = st.session_state.raw_datasets
processed_datasets = st.session_state.processed_datasets

if not raw_datasets:
    st.info("Upload your three datasets to begin.")
    st.stop()

if len(raw_datasets) != 3:
    st.warning(f"{len(raw_datasets)} readable dataset(s) found. Exactly three are required for integration.")

# ============================================================
# CENTRAL PREPROCESSING PIPELINE
# ============================================================

st.header("Preprocessing Pipeline")
st.write("Choose the treatment methods, then run the pipeline. Each run starts from the original uploaded files.")

c1, c2, c3 = st.columns(3)
with c1:
    missing_method = st.selectbox("Missing-value method", ["Median", "Mean", "Mode", "Remove Rows"], key="pipeline_missing_method")
with c2:
    outlier_method = st.selectbox("Outlier detection", ["IQR", "Z-score"], key="pipeline_outlier_method")
with c3:
    outlier_action = st.selectbox("Outlier treatment", ["Cap", "Remove Rows"], key="pipeline_outlier_action")

outlier_threshold = st.slider("Z-score threshold", 1.0, 5.0, 3.0, 0.5, key="pipeline_z_threshold") if outlier_method == "Z-score" else 3.0
st.caption(
    f"Missing-value treatment and outlier detection are applied only to indicator columns for {YEAR_START}-{YEAR_END}. "
    "Country names, country codes, and other metadata are not imputed."
)

if st.button("Process All Datasets", type="primary", disabled=(len(raw_datasets) != 3), use_container_width=True):
    new_processed = {}
    new_reports = {}
    with st.spinner("Processing datasets..."):
        for filename, original in raw_datasets.items():
            working = original.copy()
            indicator_columns = get_year_columns(working)
            working, missing_report = clean_missing_values(working, indicator_columns, missing_method)
            working, outlier_report = clean_outliers(
                working, indicator_columns, outlier_method, outlier_action, outlier_threshold
            )
            metadata_columns = [column for column in working.columns if column not in indicator_columns]
            metadata_missing = int(working[metadata_columns].isna().sum().sum()) if metadata_columns else 0
            new_processed[filename] = working
            new_reports[filename] = {
                "missing": missing_report,
                "outliers": outlier_report,
                "metadata_missing": metadata_missing,
                "rows_before": len(original),
                "rows_after": len(working),
                "indicator_columns": len(indicator_columns),
            }

    st.session_state.processed_datasets = new_processed
    st.session_state.pipeline_report = new_reports
    st.session_state.pipeline_complete = True
    st.session_state.balanced_dataset = None
    st.session_state.warehouse_path = None
    st.success("All three datasets have been processed.")
    st.rerun()

if st.session_state.pipeline_complete:
    reports = st.session_state.pipeline_report
    total_filled = sum(item["missing"]["indicator_missing_filled"] for item in reports.values())
    total_outlier_cells = sum(item["outliers"]["outlier_cells"] for item in reports.values())
    total_rows_removed_missing = sum(item["missing"]["rows_removed"] for item in reports.values())
    total_rows_removed_outliers = sum(item["outliers"]["rows_removed"] for item in reports.values())

    a, b, c, d = st.columns(4)
    a.metric("Datasets Processed", len(reports))
    b.metric("Indicator Missing Values Filled", total_filled)
    c.metric("Outlier Cells Detected", total_outlier_cells)
    d.metric("Rows Removed", total_rows_removed_missing + total_rows_removed_outliers)

    with st.expander("Detailed preprocessing report", expanded=True):
        report_rows = []
        for filename, item in reports.items():
            report_rows.append({
                "Dataset": filename,
                "Rows Before": item["rows_before"],
                "Rows After": item["rows_after"],
                "Indicator Missing Before": item["missing"]["indicator_missing_before"],
                "Indicator Missing After": item["missing"]["indicator_missing_after"],
                "Indicator Values Filled": item["missing"]["indicator_missing_filled"],
                "Metadata Missing (not imputed)": item["metadata_missing"],
                "Outlier Cells": item["outliers"]["outlier_cells"],
                "Rows With Outliers": item["outliers"]["unique_rows_with_outliers"],
                "Rows Removed for Missing Data": item["missing"]["rows_removed"],
                "Rows Removed for Outliers": item["outliers"]["rows_removed"],
            })
        st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
    st.caption("Outlier cells count individual unusual values. Rows with outliers count unique records, so these figures are not expected to be equal.")
else:
    st.info("The preprocessing report will appear here after you run the pipeline.")

st.divider()

# ============================================================
# INTEGRATION IS NOT CREATED UNTIL THE PIPELINE HAS RUN
# ============================================================

integrated = None
integration_error = None
if st.session_state.pipeline_complete:
    integrated, integration_error = build_integrated_data(st.session_state.processed_datasets)

# ============================================================
# DASHBOARD TABS
# ============================================================

overview_tab, compare_tab, leakage_tab, balance_tab, warehouse_tab = st.tabs([
    "Overview", "Before / After", "Data Leakage Review", "Data Balancing", "Data Warehouse"
])

with overview_tab:
    st.subheader("Dataset Exploration")
    for filename, frame in processed_datasets.items():
        with st.expander(filename, expanded=False):
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("Rows", len(frame))
            x2.metric("Columns", len(frame.columns))
            x3.metric("Missing Values", int(frame.isna().sum().sum()))
            x4.metric("Duplicate Rows", int(frame.duplicated().sum()))
            years = get_year_columns(frame, all_years=True)
            if years:
                st.caption(f"Available year columns: {min(years)}-{max(years)}; integration uses {YEAR_START}-{YEAR_END}.")
            st.dataframe(frame.head(10), use_container_width=True)
            types = pd.DataFrame({"Column": frame.columns, "Data Type": frame.dtypes.astype(str).values})
            st.dataframe(types, use_container_width=True, hide_index=True)

with compare_tab:
    st.subheader("Cleaning Results")
    if not st.session_state.pipeline_complete:
        st.info("Run the preprocessing pipeline to compare original and processed data.")
    else:
        selected = st.selectbox("Choose dataset", list(raw_datasets.keys()), key="compare_dataset")
        before = raw_datasets[selected]
        after = processed_datasets[selected]
        year_columns = get_year_columns(before)
        before_missing = int(before[year_columns].isna().sum().sum()) if year_columns else 0
        after_missing = int(after[year_columns].isna().sum().sum()) if year_columns else 0
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", len(after), delta=len(after) - len(before))
        m2.metric("Indicator Missing Values", after_missing, delta=after_missing - before_missing, delta_color="inverse")
        m3.metric("Duplicate Rows", int(after.duplicated().sum()), delta=int(after.duplicated().sum()) - int(before.duplicated().sum()), delta_color="inverse")
        st.write("Original dataset")
        st.dataframe(before.head(10), use_container_width=True)
        st.write("Processed dataset")
        st.dataframe(after.head(10), use_container_width=True)
        st.download_button("Download processed CSV", after.to_csv(index=False).encode("utf-8"), file_name=f"processed_{selected}", mime="text/csv")

with leakage_tab:
    st.subheader("Data Leakage Review")
    st.warning("Leakage depends on the prediction scenario. A feature is not automatically leakage because of its name or correlation.")
    if not st.session_state.pipeline_complete:
        st.info("Run preprocessing before reviewing the integrated dataset.")
    elif integrated is None:
        st.error(integration_error or "The three datasets could not be integrated.")
    else:
        targets = [column for column in ["GDP Growth", "Inflation", "Private Sector Credit"] if column in integrated.columns]
        if not targets:
            st.warning("No supported indicator target was found. Check the uploaded filenames.")
        else:
            target = st.selectbox("Prediction target", targets, key="leakage_target")
            features = [column for column in integrated.columns if column != target]
            suspicious = find_suspicious_features(features, target)
            other_indicators = [column for column in targets if column != target]
            potential_risks = list(dict.fromkeys(suspicious + other_indicators))
            if potential_risks:
                st.warning("Review these features carefully. Same-year indicators may not be available at prediction time.")
                st.write(", ".join(potential_risks))
            excluded = st.multiselect("Exclude features from the model dataset", features, default=potential_risks, key="leakage_excluded")
            usable = [column for column in features if column not in excluded]
            if usable:
                model_data = integrated[usable + [target]].dropna(subset=[target])
                st.caption(f"{len(usable)} features retained; {len(model_data)} target records available.")
                st.dataframe(model_data.head(15), use_container_width=True)
                st.download_button("Download leakage-reviewed dataset", model_data.to_csv(index=False).encode("utf-8"), file_name="leakage_reviewed.csv", mime="text/csv")
            else:
                st.warning("No features remain. Keep at least one valid feature.")
            st.info("For forecasting, use only information that would be known at the prediction date. Consider shifting indicators to prior years.")

with balance_tab:
    st.subheader("Classification Data Balancing")
    st.write("For this demonstration, GDP Growth is converted into two classes. Balancing is performed on this classification sample only.")
    if not st.session_state.pipeline_complete:
        st.info("Run preprocessing before balancing the integrated data.")
    elif integrated is None or "GDP Growth" not in integrated.columns:
        st.error(integration_error or "GDP Growth is required. Check the uploaded filenames.")
    else:
        threshold = st.number_input("GDP growth classification threshold (%)", value=0.0, step=0.5, key="balance_threshold")
        balance_data = integrated.copy()
        balance_data["Growth Category"] = pd.NA
        valid = balance_data["GDP Growth"].notna()
        balance_data.loc[valid & (balance_data["GDP Growth"] > threshold), "Growth Category"] = "Positive Growth"
        balance_data.loc[valid & (balance_data["GDP Growth"] <= threshold), "Growth Category"] = "Zero or Negative Growth"
        distribution = balance_data["Growth Category"].value_counts()
        st.write("Original class distribution")
        st.bar_chart(distribution)
        st.dataframe(distribution.rename("Records").reset_index(), use_container_width=True, hide_index=True)
        method = st.radio("Balancing method", ["Oversampling", "Undersampling"], horizontal=True, key="balance_method")
        if st.button("Balance Classes", type="primary", key="balance_classes"):
            st.session_state.balanced_dataset = balance_classes(balance_data, "Growth Category", method)
            st.session_state.balanced_method = method
        balanced = st.session_state.balanced_dataset
        if balanced is not None:
            balanced_counts = balanced["Growth Category"].value_counts()
            st.write("Balanced class distribution")
            st.bar_chart(balanced_counts)
            st.dataframe(pd.DataFrame({"Before": distribution, "After": balanced_counts}).fillna(0), use_container_width=True)
            st.metric("Records in balanced dataset", len(balanced))
            st.download_button("Download balanced dataset", balanced.to_csv(index=False).encode("utf-8"), file_name="balanced_dataset.csv", mime="text/csv")
            st.caption("This balanced sample is for classification experiments only. It does not replace the warehouse data.")

with warehouse_tab:
    st.subheader("SQLite Data Warehouse")
    if not st.session_state.pipeline_complete:
        st.info("The data warehouse is unavailable until all three datasets have been processed. Run the preprocessing pipeline first.")
    elif integrated is None:
        st.error(integration_error or "The integrated dataset could not be created.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Integrated Country-Year Records", len(integrated))
        c2.metric("Countries", integrated["Country Code"].nunique())
        c3.metric("Years", integrated["Year"].nunique())
        st.caption(f"The integrated table contains unique country-year records for {YEAR_START}-{YEAR_END}; rows with all three indicators missing are excluded.")
        with st.expander("Warehouse schema", expanded=True):
            st.markdown("""
            **Dimension tables**
            - `dim_country`: country code and country name.
            - `dim_year`: distinct years from the selected period.

            **Fact table**
            - `fact_economic_indicators`: one row per country and year, with the three indicator values.

            **Staging tables**
            - One processed source table for each uploaded dataset.
            """)
        if st.button("Save to Data Warehouse", type="primary"):
            try:
                path = save_warehouse(processed_datasets, integrated)
                st.session_state.warehouse_path = path
                st.success("Data saved to the SQLite warehouse.")
            except Exception as error:
                st.error(f"Warehouse save failed: {error}")
        path = st.session_state.warehouse_path
        if path and os.path.exists(path):
            with open(path, "rb") as db_file:
                st.download_button("Download SQLite database", db_file.read(), file_name="business_warehouse.db", mime="application/octet-stream")
            st.divider()
            st.write("Inspect saved warehouse tables")
            try:
                with sqlite3.connect(path) as connection:
                    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", connection)["name"].tolist()
                    if tables:
                        chosen = st.selectbox("Select a table", tables, key="warehouse_table")
                        preview = pd.read_sql_query(f'SELECT * FROM "{chosen}" LIMIT 100', connection)
                        st.caption(f"Showing up to 100 rows from {chosen}.")
                        st.dataframe(preview, use_container_width=True)
            except Exception as error:
                st.error(f"Could not inspect warehouse tables: {error}")

st.divider()
st.caption("Business Data Mining Dashboard | Data Preprocessing and Data Warehousing")
