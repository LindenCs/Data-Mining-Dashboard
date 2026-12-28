# Business Data Mining and Predictive Analytics Dashboard

An upload-driven Streamlit dashboard that executes a complete KDD (Knowledge Discovery in Databases) workflow on three official World Bank / macroeconomic datasets for analyzing economic growth, inflation, and private-sector credit. The dashboard is intentionally analytically empty until a user uploads all three valid datasets and explicitly runs the workflow.

## Architecture: two separate workflows

### 1. User-facing dashboard workflow

- Entry point: `app.py`.
- Execution engine: `scripts/kdd_engine.py`.
- Flow: `Waiting for uploads` -> `Validating` -> `Ready to process` -> `Processing` -> `Completed` / `Failed`.
- On each dashboard session, the warehouse and Data Mart are reset to an empty state. No classification metrics, predictions, association rules, findings, charts, or populated warehouse/mart records are displayed before a successful upload and processing run.
- The landing page (`Executive Overview`) explains the project objectives, the three required datasets, validation state, workflow instructions, and current lifecycle status.
- The user uploads the three files through the file uploader. Validation checks file contents and structure, not filenames. Renamed official files with correct content are accepted.
- Processing is blocked until exactly three files are present and all three valid roles are matched. Invalid or mismatched files produce specific validation errors.
- Clicking `Process KDD Workflow` executes the complete KDD pipeline on the uploaded bytes in the current session.
- Replacing or removing any uploaded file changes the upload signature, immediately clears prior in-memory results, empties the warehouse/mart, and requires validation and processing again.
- If processing fails, all results are cleared, databases are emptied, and result pages remain locked; no partial or stale outputs are exposed.
- Result pages (`Data Preparation`, `Uploaded Data KDD`, `Warehouse & Data Mart`, `Classification`, `Association Rules`, `Interpretation & Evaluation`) render only when the session status is `Completed` and the completed execution's upload signature matches the current validated uploads.

### 2. Development-time / verification workflow

- Training and reference artifacts under `models/` were produced during development and are read-only for the dashboard.
- `scripts/run_kdd_verification.py` is a separate development verification workflow. It runs the engine on copies of the three reference files in an isolated temporary database/artifact directory, verifies reproduction against saved reference artifacts, and writes reports under `docs/verification/`.
- Verification outputs are never loaded by the dashboard as user-facing results.
- Classification models are **not retrained** during dashboard execution. The saved preprocessing pipeline and trained models are loaded read-only for inference after feature-schema validation.
- Association rules are **not loaded** from saved reference rule files during dashboard execution. Apriori runs fresh in every successful execution on the transformed current uploaded data.

## Official datasets

Documented in detail in `data/reference/DATASET_DOCUMENTATION.md`.

| Role | Official file in `data/reference/` | Source | Records | Coverage |
| --- | --- | --- | ---: | --- |
| Historical prepared growth panel | `historical_economic_growth_kdd_dataset.csv` | Prepared World Bank WDI / project macroeconomic panel (byte-identical copy of `data/processed/ml/economic_growth_ml_dataset_raw.csv`) | 11,250 rows, 18 columns | 214 countries, 1961–2025 |
| Inflation | `world_bank_inflation_FP.CPI.TOTL.ZG.csv` | World Bank WDI `FP.CPI.TOTL.ZG`, Official API CSV | 266 entity rows, 70 columns | 266 entities, 1960–2025 |
| Private-sector credit | `world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv` | World Bank WDI `FS.AST.PRVT.GD.ZS`, Official API CSV | 266 entity rows, 70 columns | 266 entities, 1960–2025 |

Direct official download URLs:

- <https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv>
- <https://api.worldbank.org/v2/en/indicator/FS.AST.PRVT.GD.ZS?downloadformat=csv>
- Underlying GDP growth WDI series: <https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv>

A separate WDI GDP growth file (`NY.GDP.MKTP.KD.ZG`) is intentionally rejected as an upload role because GDP growth is already embedded in the prepared historical panel. The validator explains this when the file is supplied in place of a required dataset.

## KDD stages executed on uploaded data

### Stage 1: Data Selection

Identifies the uploaded files by content (schema/profile for historical data; WDI preamble, `Indicator Code`, and structure for the two WDI series), selects the analysis entities, indicators, attributes, and period coverage, and records the content manifest and SHA-256 fingerprints.

### Stage 2: Data Preprocessing

- Missing-value analysis and treatment (saved classification preprocessing pipeline uses median imputation with missingness indicators; WDI missing values remain SQL NULL).
- Duplicate country-year key detection.
- Outlier detection using the established IQR methodology for the eight raw historical features. Outliers are reported and retained, not removed or capped. The official run flags 3,454 outlier cells across 2,906 rows (25.83%); outcome outliers are reported separately (823 cells/rows).
- Data consistency, identifier/year validation, target/label consistency, split verification, unusable-record reporting, and lag cross-checks between the historical lag columns and uploaded WDI series at year `t-1`.
- Lag cross-check verification: inflation 8,779 observed matching pairs with 0 mismatches; private-sector credit 7,456 observed matching pairs with 0 mismatches (missing pairs reported separately).

### Stage 3: Data Transformation

- Normalizes common keys to `Country Code` and `Year` and integrates the three datasets into an entity-year analytical table with measures `GDP Growth`, `Inflation`, and `Private Sector Credit`.
- Official execution produces 14,328 rows covering 1960–2025 with no duplicate country-year keys and missing values retained as NULL.
- Prepares chronological classification splits (train ≤ 2006, validation 2007–2016, test ≥ 2017) and validates the feature schema required by the saved preprocessing pipeline.
- Prepares association-rule mining inputs using the established complete-case method and discretization: growth outcome categories (`Negative/Zero`, `Low Positive`, `High Positive` split at the median positive growth) and tertiles for inflation, private-sector credit, unemployment, and exports.
- Complete-case association dataset: 4,037 rows, 165 countries, 1992–2025.

### Stage 4: Data Mining

#### A. Classification

- Saved read-only artifacts: `models/growth_classification/preprocessing_pipeline_reference.joblib` (median `SimpleImputer(add_indicator=True)` + `StandardScaler`, 8 raw features -> 16 transformed features), `decision_tree_best.joblib`, and `random_forest_best.joblib`.
- Target: binary `Positive Growth` vs `Zero/Negative Growth`.
- Corrected feature-name inputs to the saved pipeline/models avoid scikit-learn warning and preserve exact methodology.
- Models are reused directly for inference; no retraining occurs in dashboard execution.
- Verified reproduction (Decision Tree, selected model):
  - Validation: accuracy 0.7962, balanced accuracy 0.6614, macro F1 0.6563.
  - Test: accuracy 0.7164, balanced accuracy 0.5755, macro F1 0.5679.
  - Random Forest and majority baseline metrics are also recomputed and compared in the UI and verification.
- Predictions are clearly distinguished from descriptive association rules in the UI.

#### B. Association Rule Mining

- Apriori is executed fresh via `mlxtend` on the transformed uploaded data in every successful run.
- Established methodology preserved: minimum support 0.015, minimum confidence 0.30, minimum lift 1.20, 18 items, up to 6 items per transaction, single growth-outcome consequent, no outcome as antecedent, lift ≥ 1.2, ranked by lift/confidence/support.
- Verified official reproduction: 998 frequent itemsets, 2,970 generated rules, 428 outcome-consequent rules, 227 filtered rules (3 Negative/Zero, 101 Low Positive, 123 High Positive).
- Dominance, threshold sensitivity, missingness audit, and limitation notes are generated from the current execution.

### Stage 5: Interpretation and Evaluation

Findings are generated dynamically by `scripts/kdd_engine.py` from the current execution's data-quality metrics, classification evaluation/feature importance, association outputs, limitations, and business/economic implications. No hardcoded findings or development-time result files are used for dashboard display.

## Warehouse, Data Mart, and execution persistence

- Warehouse: `database/business_warehouse.db` (or `KDD_DATABASE_DIR` when set). On successful execution it is rebuilt atomically from the current uploaded data with staging tables (`staging_historical_kdd_dataset`, `staging_wb_inflation`, `staging_wb_private_sector_credit`), `dim_country`, `dim_year`, and `fact_economic_indicators`.
- Data Mart: `database/economic_analysis_mart.db` (same database directory override). Star schema `Dim_Country`, `Dim_Year` (check 1960–2025), `Fact_Economic_Indicators`, primary/foreign keys, indexes and views.
- Official execution validation: 14,328 fact rows in both warehouse and mart, 262 entities, 66 years, no duplicate fact keys, no orphan warehouse keys, no mart foreign-key violations.
- Both databases are emptied on upload changes, before processing, and after failures.
- Per-execution artifacts are persisted in isolated directories under `data/execution_runs/<execution_id>/` (override with `KDD_EXECUTION_RUNS_DIR`), written via temporary directory and atomic rename. Files include `execution_summary.json`, quality CSVs, classification metrics/predictions, association rules/report/dominance/sensitivity, cleaned historical dataset, and integrated dataset.
- In-memory results exist only in the Streamlit session and are tied to the current upload signature.

## Running the dashboard

From the project root (Windows virtual environment present in the repository):

```bash
venv/Scripts/streamlit run app.py
```

Then open the Streamlit URL, upload the three files from `data/reference/` on `Executive Overview`, wait for `Ready to process`, and click `Process KDD Workflow`.

## Tests and verification

Automated tests use isolated temporary databases and artifact directories:

```bash
venv/Scripts/python.exe -m unittest discover -s tests -v
```

The suite in `tests/test_kdd_workflow.py` verifies:

- clean initial dashboard with no analytical results;
- blocking with one/two files;
- meaningful rejection of unsupported/duplicate/corrupt files;
- acceptance of renamed official files by content;
- complete processing and all result pages;
- saved-model inference only (no retraining);
- fresh Apriori generation reproducing reference counts/rules;
- warehouse/mart population and integrity;
- dynamic interpretation;
- replacement invalidation and failed-execution stale-result prevention;
- reference dataset/model artifacts remain unchanged.

Separate development verification:

```bash
venv/Scripts/python.exe -I scripts/run_kdd_verification.py
```

Results are written to `docs/verification/`, including `verification_report.md` and `verification_summary.json`.

See also:

- `PROJECT_DOCUMENTATION.md` — comprehensive documentation of purpose, aims, datasets, each KDD step, architecture, database design, dashboard pages, UI palette, and verification.
- `docs/KDD_VERIFICATION_REPORT.md` — actual test and end-to-end verification outcomes.
- `data/reference/DATASET_DOCUMENTATION.md` — selected dataset documentation.
- `data/processed/ml/DATASET_REPORT.md` — historical ML dataset preparation report.
- `models/growth_classification/MODEL_EVALUATION_REPORT.md` — classification methodology and evaluation.
- `models/association_rules/ASSOCIATION_RULES_REPORT.md` — association-rule methodology and evaluation.

## Project layout

```text
app.py                              Streamlit dashboard and upload lifecycle
scripts/kdd_engine.py               KDD execution engine, validation, databases, artifacts
scripts/run_kdd_verification.py     Isolated development verification workflow
scripts/prepare_ml_dataset.py       Historical ML dataset preparation (development)
scripts/train_evaluate_models.py    Classification training/evaluation (development)
data/reference/                     Three official datasets and dataset documentation
data/processed/ml/                  Historical prepared ML datasets and reports
data/raw/ml_training/               Supporting official WDI source downloads and master panel
models/growth_classification/       Saved read-only preprocessing pipeline and models
models/association_rules/           Saved development association-rule reference artifacts
database/                           SQLite warehouse and Economic Analysis Data Mart
docs/verification/                  Development verification outputs and reports
docs/KDD_VERIFICATION_REPORT.md     Final end-to-end verification report
tests/test_kdd_workflow.py          Automated workflow tests
```
