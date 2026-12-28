# Historical ML Dataset Report — Country GDP Growth Classification
Prepared (UTC): 2026-12-27T22:56:28.260239+00:00
No classifiers were trained. No resampling or balancing was applied. The existing SQLite warehouse and Economic Analysis Data Mart were not modified.
## 1. Source inspection and data-quality findings
- Input Parquet `data\raw\ml_training\global_worldbank_wdi_master.parquet` exists, is a valid Parquet file (magic `PAR1`), and reads as 17,490 rows × 31 columns.
- Coverage: 1960–2025 (66 years), 265 unique entity codes: 217 countries and 48 regional/economic aggregates.
- Duplicate checks: country_code+year = 0, entity_id+year = 0, full rows = 0.
- The Parquet contains inflation (`inflation_rate_cpi_pct`) and a column named `gdp_growth_rate_pct`, but **no private-sector-credit column** (searched credit/bank/private/loan/finance).
### Critical verification result: parquet GDP-growth column is not real GDP growth

- `gdp_growth_rate_pct` vs official WDI `NY.GDP.MKTP.KD.ZG` on 14,278 overlapping rows: correlation 0.4512092326920936, MAE 8.80013427912411 percentage points.
- `gdp_growth_rate_pct` equals `(gdp_current_usd / prior_year_gdp_usd - 1) × 100` for 100.0% of 14,542 comparable rows, proving it is **nominal current-USD GDP growth**, not real GDP growth.
- Inflation in the Parquet is close to official `FP.CPI.TOTL.ZG` (overlap 11,535 rows; 98.93% within 0.01 pp), with small revision differences.
- Resolution: downloaded official full-history World Bank WDI CSVs for real GDP growth (`NY.GDP.MKTP.KD.ZG`), inflation (`FP.CPI.TOTL.ZG`), and domestic credit to private sector (% of GDP, `FS.AST.PRVT.GD.ZS`) covering 1960–2025, and used those official series for the prediction target and core lagged predictors. No records were fabricated and the Parquet was not silently replaced; the exact discrepancy is documented above.
- Official downloaded series non-null coverage:
  - GDP growth: 14,400 non-null cells across 262 entities (1960–2025 file; values start 1961).
  - Inflation: 11,545 non-null cells across 241 entities.
  - Private-sector credit: 9,956 non-null cells across 234 entities.
- Entity classification was verified against World Bank `Metadata_Country`: 217 countries and 48 aggregates; this matches the Parquet `is_country`/`entity_type` split exactly. Official files additionally contain unclassified `INX`, which was excluded.
### Parquet missing values (all rows / country rows only)

| column | missing_all | pct_all | missing_country_rows | pct_country_rows |
| --- | --- | --- | --- | --- |
| gdp_current_usd | 2679 | 15.320 | 2558 | 17.860 |
| population_total | 30 | 0.170 | 30 | 0.210 |
| inflation_rate_cpi_pct | 5943 | 33.980 | 5171 | 36.110 |
| unemployment_rate_pct | 9279 | 53.050 | 7791 | 54.400 |
| exports_pct_gdp | 6063 | 34.670 | 5293 | 36.960 |
| real_interest_rate_pct | 12709 | 72.660 | 9541 | 66.620 |
| gdp_per_capita_usd | 2679 | 15.320 | 2558 | 17.860 |
| prior_year_gdp_usd | 2913 | 16.660 | 2744 | 19.160 |
| gdp_growth_rate_pct | 2948 | 16.860 | 2779 | 19.400 |
| prior_year_population | 295 | 1.690 | 247 | 1.720 |
| population_growth_rate_pct | 295 | 1.690 | 247 | 1.720 |
## 2. ML population, target, and exclusions
- Population: individual countries only; 48 regional/economic aggregate entities were excluded (3,168 Parquet rows).
- Country-year grid: 14,322 rows (217 countries × 66 years, 1960–2025).
- Target: official WDI real GDP growth (`NY.GDP.MKTP.KD.ZG`, annual %). Positive Growth = growth > 0; Zero/Negative Growth = growth <= 0.
- Target available for 11,420 country-year rows across 214 countries; 2,902 country-year rows had no target and were excluded (countries with no target at all: GIB, PRK, VGB).
- Feature-coverage rule: require at least 3 of 8 lagged features observed before year t. This excluded 170 of 11,420 target rows (1.49%).
- Final usable observations: **11,250** country-year rows, **214** countries, years **1961–2025**.
### Exclusions accounting

| exclusion_reason | excluded | unit |
| --- | --- | --- |
| Regional/economic aggregate entities excluded (not individual countries) | 48 | entities |
| Country-year rows with missing official GDP growth target | 2902 | country-year rows |
| Insufficient lagged predictor coverage (<3 of 8 observed) | 170 | country-year rows |
| Duplicate country-year rows removed | 0 | country-year rows |
Accounting check: 3,168 aggregate rows + 2,902 missing-target rows + 170 insufficient-feature rows + 0 duplicates + 11,250 final rows = 17,490 Parquet rows.
## 3. Selected features and definitions

All features are lagged to exact year t−1 using country_code and explicit lag-year merge. No current-year target or current-year predictor values are used. The target continuous value and label are stored only as target columns.

| feature | definition | source | transformation |
| --- | --- | --- | --- |
| growth_lag1_pct | Real GDP growth, annual %, in year t-1 | Official WDI NY.GDP.MKTP.KD.ZG | Explicit lag on country_code and exact year t-1; no interpolation |
| inflation_lag1_pct | Consumer-price inflation, annual %, in year t-1 | Official WDI FP.CPI.TOTL.ZG | Explicit lag on country_code and exact year t-1; no interpolation |
| credit_lag1_pct_gdp | Domestic credit to private sector, % of GDP, in year t-1 | Official WDI FS.AST.PRVT.GD.ZS | Explicit lag on country_code and exact year t-1; no interpolation |
| unemployment_lag1_pct | Unemployment rate, % of labor force, in year t-1 | Supplied WDI master parquet column unemployment_rate_pct | Explicit lag on country_code and exact year t-1 |
| exports_lag1_pct_gdp | Exports of goods and services, % of GDP, in year t-1 | Supplied WDI master parquet column exports_pct_gdp | Explicit lag on country_code and exact year t-1 |
| real_interest_lag1_pct | Real interest rate, %, in year t-1 | Supplied WDI master parquet column real_interest_rate_pct | Explicit lag on country_code and exact year t-1 |
| log_gdp_per_capita_lag1 | Natural log of GDP per capita (current US$) in year t-1 | Supplied WDI master parquet column gdp_per_capita_usd | Explicit lag on country_code and exact year t-1, then ln(x) for x > 0 |
| population_growth_lag1_pct | Population growth, annual %, in year t-1 | Supplied WDI master parquet column population_growth_rate_pct | Explicit lag on country_code and exact year t-1 |
### Excluded from features

- Current-year GDP growth (target leakage)
- Parquet gdp_growth_rate_pct (verified nominal current-USD growth, not official real GDP growth)
- Current-year inflation, credit, unemployment, exports, real interest rate, GDP per capita, population growth (use lagged t-1 values instead)
- Identifiers country_code, country_name, region, income_group, and year (retained for traceability and splitting, not used as predictors to prevent memorization and current-classification leakage)
- Any target-derived variable

Additional rationale: previous-year real GDP growth is included because it is known before year t and captures growth persistence/serial correlation; it is not the current-year target. The target definition counts exact zero growth as Zero/Negative Growth (16 exact-zero rows; 1955 strictly negative rows).
## 4. Missing values and transformations

- Before preparation (raw lagged feature matrix, 90,000 cells): 20,596 missing cells (22.88%); 8,698 of 11,250 rows (77.32%) have at least one missing feature; 2,552 rows are complete across all 8 features.
- Missing handling: rows with fewer than 3 observed predictors were excluded; remaining missing feature values were imputed with training-split medians only. `SimpleImputer(add_indicator=True)` adds a missing-indicator flag for every feature with missing training values (growth_lag1_pct, inflation_lag1_pct, credit_lag1_pct_gdp, unemployment_lag1_pct, exports_lag1_pct_gdp, real_interest_lag1_pct, log_gdp_per_capita_lag1, population_growth_lag1_pct).
- After preparation (processed splits): 0 missing cells; all processed feature values are finite.
- Transformations: exact-year lag join; `log_gdp_per_capita_lag1 = ln(gdp_per_capita_usd_{t-1})` (non-positive values guarded, 0 affected); training-only median imputation; missing indicators; training-only StandardScaler. All imputer and scaler parameters were fit on the 1961–2006 training split only. Raw splits contain the 8 raw lagged features; processed splits contain the 16 model columns (8 imputed/scaled features + 8 standardized missing-indicator columns).
- No oversampling, undersampling, or synthetic balancing was applied before or after the split. No classifiers were trained.
### Missingness by feature (before preprocessing)

| feature | missing | missing_pct | train_missing | validation_missing | test_missing | imputed_with_train_median |
| --- | --- | --- | --- | --- | --- | --- |
| growth_lag1_pct | 119 | 1.060 | 112 | 6 | 1 | 119 |
| inflation_lag1_pct | 2471 | 21.960 | 2000 | 232 | 239 | 2471 |
| credit_lag1_pct_gdp | 3794 | 33.720 | 3006 | 415 | 373 | 3794 |
| unemployment_lag1_pct | 5097 | 45.310 | 4613 | 253 | 231 | 5097 |
| exports_lag1_pct_gdp | 2488 | 22.120 | 1950 | 304 | 234 | 2488 |
| real_interest_lag1_pct | 6553 | 58.250 | 4968 | 722 | 863 | 6553 |
| log_gdp_per_capita_lag1 | 21 | 0.190 | 18 | 0 | 3 | 21 |
| population_growth_lag1_pct | 53 | 0.470 | 53 | 0 | 0 | 53 |
### Training-only imputation medians (selected feature units; log GDP per capita is already log-transformed)

| feature | train_median |
| --- | --- |
| growth_lag1_pct | 3.965 |
| inflation_lag1_pct | 6.210 |
| credit_lag1_pct_gdp | 20.952 |
| unemployment_lag1_pct | 6.860 |
| exports_lag1_pct_gdp | 25.619 |
| real_interest_lag1_pct | 5.950 |
| log_gdp_per_capita_lag1 | 7.093 |
| population_growth_lag1_pct | 1.997 |
## 5. Feature distributions and outliers

| feature | count | missing_pct | median | p05 | p95 | min | max | iqr_outliers | iqr_outlier_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| growth_lag1_pct | 11131 | 1.060 | 3.766 | -5.497 | 11.758 | -64.047 | 149.973 | 815 | 7.320 |
| inflation_lag1_pct | 8779 | 21.960 | 4.839 | -0.244 | 35.726 | -17.640 | 65374.082 | 817 | 9.310 |
| credit_lag1_pct_gdp | 7456 | 33.720 | 27.517 | 4.006 | 133.830 | 0.008 | 7600.641 | 573 | 7.690 |
| unemployment_lag1_pct | 6153 | 45.310 | 6.312 | 1.303 | 19.894 | 0.100 | 38.800 | 208 | 3.380 |
| exports_lag1_pct_gdp | 8762 | 22.120 | 29.169 | 8.243 | 83.893 | 0.000 | 433.836 | 362 | 4.130 |
| real_interest_lag1_pct | 4697 | 58.250 | 5.455 | -10.398 | 21.105 | -97.693 | 628.320 | 450 | 9.580 |
| log_gdp_per_capita_lag1 | 11229 | 0.190 | 7.718 | 5.099 | 10.715 | 2.468 | 12.571 | 0 | 0.000 |
| population_growth_lag1_pct | 11197 | 0.470 | 1.677 | -0.502 | 3.943 | -24.021 | 24.235 | 229 | 2.050 |
- IQR outliers (Q1−1.5×IQR to Q3+1.5×IQR) are common in inflation, credit, and real interest rates. Across all features, 2,906 of 11,250 rows (25.83%) have at least one IQR outlier feature.
- Handling: no outlier rows were removed and no values were capped or winsorized. These extreme values represent genuine macroeconomic episodes (e.g., hyperinflation, post-conflict rebounds, financial crises); removing them would distort the historical class population. StandardScaler is fit on training data only; tree-based models are recommended later to limit residual outlier influence.
## 6. Target class distribution

- Overall: Positive Growth 9,279 (82.48%); Zero/Negative Growth 1,971 (17.52%).
- Continuous target (GDP growth, annual %): mean 3.633, median 3.747, p05 -5.442, p95 11.652, min -64.047, max 149.973.

| split | rows | countries | year_min | year_max | positive_growth | positive_growth_pct | zero_negative_growth | zero_negative_growth_pct | rows_with_any_missing_feature | rows_complete_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 7307 | 205 | 1961 | 2006 | 6043 | 82.700 | 1264 | 17.300 | 6517 | 790 |
| validation | 2085 | 212 | 2007 | 2016 | 1722 | 82.590 | 363 | 17.410 | 1084 | 1001 |
| test | 1858 | 211 | 2017 | 2025 | 1514 | 81.490 | 344 | 18.510 | 1097 | 761 |
## 7. Chronological split and leakage prevention

- Split method: chronological by target year, with no random shuffling and no country holdout: train = 1961–2006, validation = 2007–2016, test = 2017–2025.
- Split sizes sum to 11,250: train 7,307 (65.0%), validation 2,085 (18.5%), test 1,858 (16.5%).
- Preprocessing leakage controls: all lags use exact previous calendar year; imputer medians and missing-indicator discovery are fit on training only; scaler mean/scale are fit on training only; validation/test are transformed with the frozen training-fitted pipeline; no resampling/balancing was applied; no classifier was trained.
- Pipeline artifact and processed split outputs were verified to reproduce identical transformations after reload.

### Limitations

- Temporal dependence and autocorrelation within countries mean validation/test observations are not independent of training history.
- Splits are not grouped by country: countries appear across multiple splits, so performance on unseen countries is not evaluated.
- Global shocks (e.g., 2008-09 crisis, COVID-19 in 2020) affect many countries in the same year and can make validation/test years structurally different from training.
- Class imbalance (about 82% positive growth) persists across splits; any balancing must be applied to the training set only after splitting.
- Early training years have lower predictor coverage, so train-only median imputation affects training data more heavily than later splits.
- 2025 values in the official series are the latest available and may be revised or incomplete for some countries (198 of 217 country targets in 2025).
- A single chronological holdout is sensitive to the specific boundary years; rolling-origin or expanding-window validation could be used later for more robust model selection.

## 8. Output artifacts

- `raw_full_csv`: `data\processed\ml\economic_growth_ml_dataset_raw.csv`
- `raw_full_parquet`: `data\processed\ml\economic_growth_ml_dataset_raw.parquet`
- `train_raw_csv`: `data\processed\ml\train_raw.csv`
- `validation_raw_csv`: `data\processed\ml\validation_raw.csv`
- `test_raw_csv`: `data\processed\ml\test_raw.csv`
- `train_processed_csv`: `data\processed\ml\train_processed.csv`
- `validation_processed_csv`: `data\processed\ml\validation_processed.csv`
- `test_processed_csv`: `data\processed\ml\test_processed.csv`
- `preprocessing_pipeline_joblib`: `data\processed\ml\preprocessing_pipeline.joblib`
- `report_json`: `data\processed\ml\dataset_report.json`
- `report_markdown`: `data\processed\ml\DATASET_REPORT.md`

### Validation checks

- parquet_valid_and_readable: True
- metadata_matches_parquet_classification: True
- duplicate_country_year_rows_in_final: True
- only_individual_countries: True
- target_binary_no_missing: True
- min_observed_features_threshold_enforced: True
- lag_features_use_exact_prior_year_only: True
- no_current_year_target_in_features: True
- splits_disjoint_by_year: True
- splits_chronological: True
- preprocessor_fit_on_train_only: True
- processed_features_no_missing: True
- processed_features_finite: True
- pipeline_reload_matches_saved_processed: True
- rows_sum_to_splits: True
- all_parquet_rows_accounted_for: True
- classifier_trained: False
- resampling_or_balancing_applied: False
- warehouse_and_mart_untouched: True
