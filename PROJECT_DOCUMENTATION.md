# Project Documentation — Business Data Mining and Predictive Analytics Dashboard

## 1. Project overview and purpose

This project is an upload-driven **Business Data Mining and Predictive Analytics Dashboard** built with Streamlit, Python, SQLite, pandas/scikit-learn, and mlxtend. Its purpose is to demonstrate a complete, reproducible **KDD (Knowledge Discovery in Databases)** workflow on macroeconomic country-year data for analyzing **economic growth, inflation, and private-sector credit**.

The dashboard is deliberately designed so that it is **analytically empty until the user uploads all three official datasets and runs the workflow**. Before that, it presents only project information, dataset requirements, validation status, and workflow instructions. No classification metrics, predictions, association rules, charts, findings, or populated warehouse/mart records are displayed from development-time results.

The project also preserves a strict separation between:

1. the **user-facing dashboard execution workflow** (`app.py` + `scripts/kdd_engine.py`), which runs on uploaded bytes; and
2. the **development-time verification workflow** (`scripts/run_kdd_verification.py`), which validates the engine against saved reference artifacts in an isolated temporary environment and writes outputs only under `docs/verification/`.

## 2. Aim and objectives

The aim is to build a business-oriented decision-support dashboard that turns raw World Bank macroeconomic indicators into validated, interpreted knowledge about economic growth patterns.

Specific objectives:

- Require a controlled, validated upload of three official datasets before exposing any analytics.
- Execute all KDD stages on the uploaded data: selection, preprocessing, transformation, classification, association rule mining, and interpretation/evaluation.
- Reuse the established, pre-trained classification models without retraining during dashboard execution.
- Mine association rules fresh on the uploaded/transformed data rather than loading saved development rules.
- Persist cleaned/integrated data in a SQLite warehouse and star-schema Economic Analysis Data Mart derived only from the current successful execution.
- Generate interpretation and evaluation findings dynamically from the current execution's computed values.
- Prevent stale or partial results when uploads change, validation fails, or processing fails.
- Keep development verification separate from user-facing results and provide automated tests that prove these behaviors.

## 3. System architecture

### 3.1 Two separate workflows

#### User-facing dashboard workflow

- **Entry point:** `app.py`
- **Execution engine:** `scripts/kdd_engine.py`
- **Lifecycle:** `Waiting for uploads` → `Validating` → `Ready to process` → `Processing` → `Completed` / `Failed`

Behavior:

- On each new session, the project warehouse and Data Mart are reset to an empty state; all result pages are locked.
- The `Executive Overview` page explains the project, objectives, dataset roles, validation status, and instructions.
- The user uploads files through a multi-file uploader. Files are identified by **content**, not filename, so renamed official files are accepted.
- Partial uploads (one or two files) remain at `Waiting for uploads` and disable processing.
- Three files with an invalid, unsupported, duplicate, corrupt, or mismatched role keep processing disabled and show concrete validation errors.
- Clicking `Process KDD Workflow` runs the complete KDD pipeline on the uploaded bytes.
- Replacing, removing, or modifying any uploaded file changes the upload content signature, clears in-memory results, empties both SQLite databases, and requires validation and processing again.
- If processing fails, all results are cleared, execution metadata is cleared, databases are emptied, and every analytical page stays locked with a no-results message.
- Result pages render only when status is `Completed` and the execution's upload signature matches the current validated uploads.

#### Development-time verification workflow

- **Script:** `scripts/run_kdd_verification.py`
- Runs the same engine on copies of the three reference files in an isolated temporary SQLite/artifact environment.
- Verifies model reload/reuse without retraining, fresh Apriori execution, reproduction of verified classification/association/data-quality results, database integrity, dynamic interpretation, zero Python warnings, and unchanged reference artifacts/hashes.
- Writes outputs only to `docs/verification/`. The dashboard never loads these outputs as user-facing results.

### 3.2 Runtime isolation and persistence

- **Project databases:** `database/business_warehouse.db` and `database/economic_analysis_mart.db` (override directory with `KDD_DATABASE_DIR`).
- **Per-execution artifacts:** `data/execution_runs/<execution_id>/` (override with `KDD_EXECUTION_RUNS_DIR`), written via a temporary directory and atomic rename.
- Artifact files include `execution_summary.json`, data-quality CSVs, classification metrics/predictions, association rules/report/dominance/sensitivity outputs, cleaned historical data, and integrated entity-year data.
- In-memory results exist only in the Streamlit session and are tied to the uploaded content signature.
- Essential paths that are read-only for dashboard execution: `data/reference/` and `models/`.

### 3.3 Repository structure

```text
app.py                              Streamlit dashboard, upload lifecycle, visualizations
scripts/kdd_engine.py               Validation, KDD execution, database build, artifacts
scripts/run_kdd_verification.py     Isolated development verification script
scripts/prepare_ml_dataset.py       Development-time historical dataset preparation
scripts/train_evaluate_models.py    Development-time classification training/evaluation
data/reference/                     Three official datasets and dataset documentation
data/processed/ml/                  Prepared historical ML datasets and reports
data/raw/ml_training/               Supporting official WDI downloads and master panel
models/growth_classification/       Saved read-only preprocessing pipeline and models
models/association_rules/           Development-time association reference artifacts
database/                           SQLite warehouse and Economic Analysis Data Mart
docs/verification/                  Development verification outputs and test logs
docs/KDD_VERIFICATION_REPORT.md     End-to-end verification report
tests/test_kdd_workflow.py          Automated workflow tests
.streamlit/config.toml              Streamlit theme configuration
requirements.txt                    Minimal runtime dependencies
```

## 4. Datasets

The three official upload datasets live in `data/reference/` and are documented in detail in `data/reference/DATASET_DOCUMENTATION.md`.

| Role | Official file | Source / indicator | Records | Attributes | Coverage | SHA-256 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Historical prepared growth panel | `historical_economic_growth_kdd_dataset.csv` | Prepared World Bank WDI / project macroeconomic panel; byte-identical to `data/processed/ml/economic_growth_ml_dataset_raw.csv` | 11,250 | 18 | 214 countries, 1961–2025 | `4195d673a487a166c554cdc31257cb408cf9a8d8bc0bf68db64763f44d5c384e` |
| Inflation | `world_bank_inflation_FP.CPI.TOTL.ZG.csv` | World Bank WDI `FP.CPI.TOTL.ZG` — inflation, consumer prices (annual %) | 266 entity rows | 70 (4 metadata + 66 years) | 266 entities, 1960–2025; 11,545 non-missing cells | `da40493a9c5c4a7c3c6cb123089906ae9e86486387dba9a3841207f8c2cf5780` |
| Private-sector credit | `world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv` | World Bank WDI `FS.AST.PRVT.GD.ZS` — domestic credit to private sector (% of GDP) | 266 entity rows | 70 (4 metadata + 66 years) | 266 entities, 1960–2025; 9,956 non-missing cells | `1486b0f505dbf83b1f5e1f1b57c344792884354080bc5aff988dc40653bffaaf` |

Direct World Bank API CSV endpoints:

- Inflation: <https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv>
- Private-sector credit: <https://api.worldbank.org/v2/en/indicator/FS.AST.PRVT.GD.ZS?downloadformat=csv>
- Underlying GDP growth series (embedded in the prepared panel): <https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv>

### 4.1 Historical prepared growth panel

- One row per individual country and year.
- **Outcome:** current-year real GDP growth (`gdp_growth_pct`). Binary classification target: `Positive Growth` if growth > 0; `Zero/Negative Growth` if growth ≤ 0.
- **Identifiers/context:** `country_code`, `country_name`, `region`, `income_group`, `year`.
- **Outcome/target columns:** `gdp_growth_pct`, `target`, `target_label`.
- **Eight lagged predictors (year t−1):** prior GDP growth (`growth_lag1_pct`), prior inflation (`inflation_lag1_pct`), prior private-sector credit (`credit_lag1_pct_gdp`), prior unemployment (`unemployment_lag1_pct`), prior exports (`exports_lag1_pct_gdp`), prior real interest rate (`real_interest_lag1_pct`), prior log GDP per capita (`log_gdp_per_capita_lag1`), prior population growth (`population_growth_lag1_pct`).
- **Metadata:** `n_observed_lag_features`, `split`.
- **Class distribution:** 9,279 Positive Growth (82.48%) and 1,971 Zero/Negative Growth (17.52%).
- **Chronological splits:** train 7,307 rows (year ≤ 2006), validation 2,085 rows (2007–2016), test 1,858 rows (year ≥ 2017).
- **Why selected:** it is the large individual-country panel needed for classification evaluation and association-rule mining, contains the exact 8-feature schema consumed by the saved classification pipeline/models, and contains the five lagged indicators + outcome used by the established Apriori methodology.

### 4.2 Inflation series (`FP.CPI.TOTL.ZG`)

- Standard World Bank WDI wide CSV with a multi-row preamble and metadata columns `Country Name`, `Country Code`, `Indicator Name`, `Indicator Code`, followed by one column per year (1960–2025).
- Missing cells (`..`) are preserved as missing and stored as `NULL`/empty in warehouse/mart facts.
- Provides official prior-year values used for lag cross-checks against `inflation_lag1_pct`, and current-year inflation for integration.

### 4.3 Private-sector credit series (`FS.AST.PRVT.GD.ZS`)

- Standard World Bank WDI wide CSV with the same 70-column structure.
- Measures domestic credit to the private sector as % of GDP.
- Provides official prior-year values for lag cross-checks against `credit_lag1_pct_gdp`, and current-year credit for integration.

### 4.4 Why the standalone WDI GDP growth file is not a fourth upload

The separate official WDI GDP growth file (`NY.GDP.MKTP.KD.ZG`) is intentionally **not** a required upload role because current-year GDP growth and lagged prior GDP growth are already embedded in the prepared historical panel. Uploading it as a separate or replacement file would duplicate a role and change the verified workflow. Validation explicitly detects this indicator and rejects it with an explanatory message.

### 4.5 Dataset relationships and integration

- Common keys: `country_code` / `Country Code` and `year` / `Year`, normalized to `Country Code` and `Year`.
- Integration produces one entity-year table with measures `GDP Growth`, `Inflation`, and `Private Sector Credit`.
- Official integrated execution result: **14,328 rows**, **262 entities**, **1960–2025**, no duplicate entity-year keys, missing measures retained as `NULL`.
- Coverage differs by dataset by design: the historical panel covers 214 individual countries (1961–2025), while the two WDI series cover 266 World Bank entities each (1960–2025, including aggregates). Mining remains restricted to individual countries in the historical panel; the mart labels entities as `Country`, `Aggregate`, or `Unknown`.

## 5. KDD workflow: each step implemented

### Stage 1 — Data Selection

What the engine does:

- Detects each uploaded file's role from content: historical panel by required 18-column schema/profile; WDI files by preamble/header structure and `Indicator Code`.
- Verifies schemas, identifiers, row/entity thresholds, year coverage, target/label consistency, numeric ranges/parses, and duplicate roles.
- Records a content manifest with filenames, byte sizes, roles, and SHA-256 fingerprints, and builds an upload content signature.

Official verified outcomes:

- Historical panel: 11,250 rows, 18 attributes, 214 countries, 1961–2025.
- Inflation: 266 rows/entities, 70 columns, 1960–2025, `FP.CPI.TOTL.ZG`.
- Private-sector credit: 266 rows/entities, 70 columns, 1960–2025, `FS.AST.PRVT.GD.ZS`.

### Stage 2 — Data Preprocessing

What the engine does:

- Missing-value analysis across the historical panel and WDI series.
- Duplicate country-year key detection and first-occurrence retention.
- Identifier checks (three-letter uppercase country codes, valid years, individual-country metadata).
- Target/label consistency checks and recomputation of chronological split labels.
- Unusable-record accounting (e.g., missing outcome, inconsistent target, insufficient lag coverage < 3 observed lag predictors).
- IQR outlier diagnostics on the eight raw historical features; outliers are **reported and retained**, not removed or capped, because historical macroeconomic extremes are genuine episodes. Outcome outliers are reported separately.
- Lag cross-checks comparing observed non-missing pairs between historical lag columns (`t−1`) and uploaded WDI series at year `t−1`.
- Missing features in classification are handled inside the saved read-only preprocessing pipeline (training-fitted median imputation + missingness indicators); no imputation is fitted on uploaded data. Complete-case deletion is used for association mining. No resampling/balancing is applied.

Official verified outcomes:

- Usable historical rows: **11,250**; unusable rows: **0**; duplicate country-year keys: **0**.
- IQR feature outlier diagnostics: **3,454 outlier cells across 2,906 rows (25.83%)**, retained.
- Outcome outlier diagnostics: **823 cells/rows**, retained and reported separately.
- Lag cross-check — inflation: **8,779 observed matching pairs**, **0 mismatched**, 2,471 missing pairs, max absolute difference 0.
- Lag cross-check — private-sector credit: **7,456 observed matching pairs**, **0 mismatched**, 3,794 missing pairs, max absolute difference 0.
- Missing pairs are reported separately and are not treated as mismatches.

### Stage 3 — Data Transformation

What the engine does:

- Normalizes keys to `Country Code` and `Year` and integrates the three uploaded datasets into an entity-year table containing `GDP Growth`, `Inflation`, and `Private Sector Credit`.
- Retains missing measures as `NULL`.
- Reproduces chronological classification splits and verifies the 8 raw feature columns / 16 transformed features expected by the saved preprocessing pipeline.
- Prepares association-rule inputs using the complete-case approach and discretization methodology:
  - **Five lagged indicators:** Prior GDP Growth, Inflation, Private-Sector Credit, Unemployment, Exports.
  - **Outcome:** current-year GDP growth category.
  - **Outcome categories:** `Negative/Zero` (GDP growth ≤ 0), `Low Positive` (0 < growth ≤ median of positive growth), `High Positive` (> median of positive growth).
  - **Indicator categories:** `Low` / `Medium` / `High` at the 33.3rd and 66.7th percentiles of the complete-case values (GDP growth uses its zero boundary + positive-median split).
  - Rows missing any selected indicator are excluded before threshold calculation (complete-case deletion); missingness is never encoded as a category.

Official verified outcomes:

- Integrated table: **14,328 rows**, **262 entities**, **1960–2025**, 0 duplicate keys.
- Classification splits: train 7,307 (≤2006), validation 2,085 (2007–2016), test 1,858 (≥2017).
- Complete-case association dataset: **4,037 rows** (35.88% of raw rows), **165 countries**, **1992–2025**; excluded 7,213 rows (64.12%).
- Complete-case outcome counts: Negative/Zero 558; Low Positive 1,740; High Positive 1,739.
- Association transaction matrix: 18 binary items (3 outcome items + 5 indicators × 3 categories), exactly 6 items per transaction.

### Stage 4A — Classification (saved model reuse only)

Methodology (established during development and preserved):

- **Target:** binary `Positive Growth` vs `Zero/Negative Growth`.
- **Saved read-only artifacts:**
  - `models/growth_classification/preprocessing_pipeline_reference.joblib`: median `SimpleImputer(add_indicator=True)` + `StandardScaler`, transforming 8 raw features into 16 model features.
  - `models/growth_classification/decision_tree_best.joblib`
  - `models/growth_classification/random_forest_best.joblib`
- **Models are loaded read-only and reused for inference only; no retraining occurs during dashboard execution.** Execution metadata records `model_retrained = False` and `saved_model_reuse_only = True`.
- Development-time tuning used training-only fits and validation-only selection with `class_weight='balanced'`, fixed seed 42:
  - Decision Tree grid: criterion × max depth × min samples split × min samples leaf; selected `gini`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight='balanced'`.
  - Random Forest grid: n estimators × max depth × min samples leaf × max features; selected `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`.
  - Selection metric: validation macro F1 (tie-breakers: balanced accuracy, Zero/Negative F1, accuracy). **Decision Tree was selected.** The test split was not used for tuning or model-family selection.
- Majority-class baseline (always predicts Positive Growth) is recomputed for context.

Verified reproduction (exactly matches saved reference metrics):

| Model | Split | Accuracy | Balanced Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Majority baseline | Validation | 0.8259 | 0.5000 | 0.4523 |
| Majority baseline | Test | 0.8149 | 0.5000 | 0.4490 |
| Decision Tree (selected) | Validation | 0.7962 | 0.6614 | 0.6563 |
| Decision Tree (selected) | Test | 0.7164 | 0.5755 | 0.5679 |
| Random Forest | Validation | 0.8206 | 0.5707 | 0.5822 |
| Random Forest | Test | 0.7944 | 0.5504 | 0.5541 |

Decision Tree confusion matrices (rows = true `[Zero/Negative, Positive]`, columns = predicted in same order):

- Validation: `[[165, 198], [227, 1495]]`
- Test: `[[121, 223], [304, 1210]]`

Interpretation notes:

- The selected Decision Tree has lower accuracy than the majority baseline but much stronger balanced accuracy and macro F1, and it detects Zero/Negative Growth cases (test recall 0.3517 vs baseline 0.0000).
- Top Decision Tree feature drivers: prior-year GDP growth (`growth_lag1_pct`, importance 0.8058), inflation missingness indicator (0.0995), prior population growth (0.0515), prior exports (0.0259), prior inflation (0.0173). Feature importance is impurity-based and not causal; missingness indicators reflect data-availability patterns.
- Predictions are presented separately from descriptive association rules in the UI.

### Stage 4B — Association Rule Mining (fresh Apriori execution)

Methodology preserved and executed fresh in every successful dashboard run via `mlxtend` (`mlxtend.frequent_patterns.apriori` + `association_rules`):

- **Configuration:** `min_support = 0.015`, `min_confidence = 0.30`, `min_lift = 1.20`, random seed 42; deterministic sorting; no sampling or random split.
- **Rule filters:** consequent must be a single GDP growth outcome item; antecedents must not contain any outcome item (no target restatement/leakage); only rules with lift ≥ 1.20 are retained; ranked by lift, confidence, support, shorter antecedent, and lexical order.
- **Metrics:** support = matching transactions / total transactions; confidence = matching transactions / antecedent-matching transactions; lift = confidence / consequent base rate; `n_observations` = matching transactions.
- **Freshness:** `executed_on_uploaded_data = True`, `saved_reference_rules_loaded = False`. Saved development rule files are never loaded as execution results.
- **Diagnostics:** dominance/concentration (country, decade, single year), threshold sensitivity, and missingness/complete-case coverage notes are generated from the current execution.

Verified reproduction (matches reference rules with max absolute support/confidence/lift difference 0):

- Frequent itemsets: **998** (by length: 18, 135, 442, 356, 46, 1).
- Generated rules (confidence ≥ 0.30): **2,970**.
- Rules with single outcome consequent and no outcome antecedent: **428**.
- Filtered ranked rules (lift ≥ 1.20): **227**:
  - Negative/Zero Growth: **3**
  - Low Positive Growth: **101**
  - High Positive Growth: **123**

Top filtered rules per outcome (official verification execution):

| Outcome | Antecedents | Support | N | Confidence | Lift |
| --- | --- | ---: | ---: | ---: | ---: |
| Negative/Zero | Prior_GDP_Growth=Negative/Zero & Private_Credit=Low | 1.78% | 72 | 39.3% | 2.85 |
| Low Positive | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 3.52% | 142 | 80.7% | 1.87 |
| High Positive | Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium | 1.88% | 76 | 76.8% | 1.78 |

Economic reading:

- Negative/zero growth is associated with combinations of prior contraction, low private-sector credit, high inflation, and high unemployment (lift up to 2.85), consistent with growth persistence and stress clustering.
- Low positive growth is associated with prior low-positive growth combined with low inflation, high private credit, and medium unemployment or exports (lift up to 1.87).
- High positive growth rules reflect momentum and labor-market conditions; some combinations can be counterintuitive and are descriptive associations, not causal effects.
- Lift > 1 means the outcome is more frequent under the antecedent than in the baseline complete-case sample; it does not imply causation.

### Stage 5 — Interpretation and Evaluation

What the engine generates:

- Data-quality findings (coverage, missingness, duplicates, outliers, lag cross-checks, unusable rows).
- Classification evaluation summary (selected model, validation/test metrics, baseline comparison, feature importance).
- Association-rule findings (counts by outcome, top rules, support/confidence/lift, coverage/complete-case caveat).
- Limitations and business/economic implications.
- Every finding is built dynamically from the current execution's computed results and tagged with the current execution ID; no hardcoded findings or development-time files are loaded.

Visualizations on the `Interpretation & Evaluation` page (all driven by the current execution):

1. Selected classifier validation vs test grouped bars (Accuracy, Balanced accuracy, Macro F1, Zero/Negative recall).
2. Test-split model comparison across majority baseline, Decision Tree, and Random Forest.
3. Historical row retention across analytical stages (raw rows, usable rows, complete-case association rows).
4. Feature drivers from the saved selected model, distinguishing economic features and missingness indicators (zero-importance omitted).
5. Filtered rules by outcome category (donut).
6. Top filtered rules by lift (horizontal bars, colored by outcome).

## 6. Warehouse and Economic Analysis Data Mart

Both SQLite databases are rebuilt atomically on each successful execution from the current uploaded data and emptied on upload changes, before processing, and on failure.

### Warehouse (`database/business_warehouse.db`)

Tables after a verified successful run:

| Table | Rows | Purpose |
| --- | ---: | --- |
| `staging_historical_kdd_dataset` | 11,250 | Cleaned uploaded historical panel |
| `staging_wb_inflation` | 266 | Uploaded official inflation wide rows |
| `staging_wb_private_sector_credit` | 266 | Uploaded official private-credit wide rows |
| `dim_country` | 262 | Normalized country/entity dimension |
| `dim_year` | 66 | Year dimension (1960–2025) |
| `fact_economic_indicators` | 14,328 | Integrated entity-year facts |

### Economic Analysis Data Mart (`database/economic_analysis_mart.db`)

Star schema:

- `Dim_Country` — 262 rows; entity type classified as `Country` / `Aggregate` / `Unknown`.
- `Dim_Year` — 66 rows, check constraint 1960–2025.
- `Fact_Economic_Indicators` — 14,328 rows with measures `GDP Growth`, `Inflation`, `Private Sector Credit`.
- Primary keys, foreign keys, indexes, and country/aggregate views.

Integrity verified in the official run:

- Warehouse duplicate fact keys: 0; orphan country keys: 0; orphan year keys: 0.
- Mart foreign-key violations: 0; duplicate fact keys: 0.
- Both databases start with 0 rows in every table in a clean project state.

## 7. Dashboard pages and UI

Navigation (`st.radio` in the sidebar, preserving existing page names):

1. **Executive Overview** — project purpose, objectives, required dataset cards, uploader, validation status/errors, lifecycle status, and `Process KDD Workflow` control.
2. **Data Preparation** — selection, data quality/missingness, outlier diagnostics, lag cross-checks, transformation and integration summaries.
3. **Uploaded Data KDD** — end-to-end execution summary, provenance, stage outputs, and artifacts for the current execution.
4. **Warehouse & Data Mart** — warehouse/mart table counts, sample records, and integrity checks.
5. **Classification** — saved-model provenance, metrics, confusion matrices, feature importance, and predictions.
6. **Association Rules** — fresh Apriori configuration, item/discretization definitions, counts, ranked/filtered rules, dominance/sensitivity diagnostics.
7. **Interpretation & Evaluation** — dynamic generated findings, six execution-derived visualizations, and supporting snapshot tables.

All analytical pages are locked until a successful execution whose upload signature matches the current uploads.

### UI color palette

The interface uses a clean light theme with an **indigo-violet palette, lavender accents, and soft lavender neutral background**:

| Token | Color | Usage |
| --- | --- | --- |
| Background | `#F5F4FA` | App background |
| Surface | `#FFFFFF` | Cards, sidebar, uploader |
| Soft surface | `#F9F8FD` | Sidebar status panel |
| Ink / Navy | `#231F3D` | Primary text, headings |
| Primary | `#5B3FA3` | Buttons, active tabs, primary accents |
| Primary dark | `#46307F` | Primary hover / strong violet accents |
| Indigo deep | `#3A2B66` | Deep indigo chart series, error accents, Negative/Zero outcome |
| Accent | `#8E77C7` | Warnings, secondary chart series |
| Accent light | `#B9A6E3` | Missingness indicators, soft chart accents |
| Muted | `#64607A` | Secondary text, captions |
| Border | `#E1DDF0` | Card and input borders |

Hero/brand gradients use `#1B1633 → #342657 → #5B3FA3` and `#231F3D → #3A2B66`; chart text/gridlines use `#4A4563`, `#5A5570`, and `#ECE9F6`. Status pills, callout accents, alerts, and all chart series use indigo, violet, lavender, and neutral tones within this palette. The Streamlit theme in `.streamlit/config.toml` matches (`primaryColor = #5B3FA3`, `backgroundColor = #F5F4FA`, `textColor = #231F3D`).

## 8. Running the project

From the project root (Windows virtual environment present):

```bash
venv/Scripts/streamlit run app.py
```

Then open the displayed URL, go to `Executive Overview`, upload the three files from `data/reference/`, wait for `Ready to process`, and click `Process KDD Workflow`.

Dependencies (`requirements.txt`): `streamlit`, `pandas`, `numpy`, `scikit-learn`, `plotly`, `joblib`, `mlxtend`.

## 9. Testing and verification

### Automated tests

Command:

```bash
venv/Scripts/python.exe -m unittest discover -s tests -v
```

Test module: `tests/test_kdd_workflow.py` — 6 tests covering:

1. Reference dataset SHA-256 values match documentation; saved preprocessing pipeline, Decision Tree, and Random Forest reload with matching feature schema.
2. Validation rejects partial sets, invalid/unsupported/duplicate/corrupt/extra files; explicitly explains standalone GDP growth rejection; accepts renamed official files by content.
3. Engine reproduces verified quality, lag cross-checks, classification, Apriori rules, DB integrity, and dynamic interpretation in isolated temp storage; reference artifacts stay unchanged.
4. Structurally valid but degenerate data fails cleanly during mining with 0 database rows and no artifact directory left behind.
5. Clean AppTest startup has 0 metrics and locked result pages; 1–2 uploads remain `Waiting for uploads` with disabled button; invalid files show errors and disabled button; renamed valid files reach `Ready to process` with enabled button.
6. Full UI upload/process renders all pages without exceptions; DB and results are generated; replacing one file clears results and DB; degenerate replacement fails with 0 DB rows and locked pages.

Latest recorded test outcome: **Ran 6 tests in 60.188s — OK**, saved in `docs/verification/test_run_output.txt` (all 6 tests pass). UI behavior is verified headlessly with Streamlit `AppTest`; AppTest emits benign `missing ScriptRunContext` warnings in bare test mode.

### Development verification

Command:

```bash
venv/Scripts/python.exe -I scripts/run_kdd_verification.py
```

Latest recorded run: execution ID `development-verification-20261228T102230Z`, exit code 0, `all_passed: true`. Checks all true:

- `saved_models_reloaded`, `saved_models_reused_without_retraining`, `apriori_executed_on_uploaded_data`
- `classification_reproduced`, `association_reproduced`, `data_quality_reproduced`, `lag_cross_checks_passed`
- `integrated_rows = 14,328`, `warehouse_fact_rows = 14,328`, `mart_fact_rows = 14,328`
- `database_integrity`, `interpretation_dynamic`, `zero_python_warnings`
- `reference_artifacts_unchanged`, `reference_hashes_match_documentation`

Outputs and detailed reports:

- `docs/verification/verification_report.md`, `verification_summary.json`, `verification_console_output.txt`
- `docs/verification/execution_summary.json`, quality CSVs, classification metrics/predictions, association rules/report
- `docs/KDD_VERIFICATION_REPORT.md` — full verification report
- `PROJECT_CLEANUP_REPORT.md` — cleanup and dependency audit

## 10. Limitations and responsible interpretation

- **Descriptive, not causal:** Association rules describe lagged associations in the complete-case sample; they do not establish causation or out-of-sample predictive performance.
- **Complete-case selection:** Association mining retains 4,037 of 11,250 rows (35.88%), covering 165 countries and 1992–2025. Missingness is not random, so earlier years and sparsely reporting countries are underrepresented.
- **Small rare-outcome cells:** Minimum support 1.5% yields small Negative/Zero rule cells (61–74 observations); rare-contraction rules are sensitive to modest data changes.
- **Quantile thresholds:** Discretization cutoffs are sample-dependent and collapse within-category magnitude, including extreme macroeconomic values in top categories.
- **Nested rules:** Apriori enumerates overlapping/nested rules; the filtered table is fully ranked rather than manually pruned, so representative rules should be read with overlap in mind.
- **Classifier generalization:** Validation/test rows are not independent (repeated countries, temporal autocorrelation, global shocks); countries overlap across splits; evaluation is not generalization to unseen countries.
- **Class imbalance:** Target classes are ~82%/18%; balanced class weights improve minority recall but precision–recall trade-offs remain. No resampling or probability-threshold tuning is applied; predictions use the default 0.5 threshold.
- **Model selection scope:** Only majority baseline, Decision Tree, and Random Forest were compared; validation window choice can change selection.
- **Feature importance:** Impurity-based importance is model-specific, can favor high-cardinality/skewed variables, and is not causal; missingness indicators reflect data-availability patterns.
- **Data revisions:** Historical World Bank/WDI values include revisions and provisional latest-year observations; future performance may change under structural change.
- **Entity coverage:** WDI files include aggregates; integration yields 262 entities, while classification/association modeling remains restricted to the historical individual-country panel.
- **No model retraining or saved-rule loading:** Dashboard execution intentionally does not retrain classifiers or load saved association rules; these are development-time artifacts or fresh-computation boundaries.
