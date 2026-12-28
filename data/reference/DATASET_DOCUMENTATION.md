# Official Datasets for the Economic Growth KDD Workflow

This directory contains the three official datasets required for dashboard uploads. They are the only inputs accepted by the upload-driven KDD workflow. The development verification workflow also uses copies of these exact files in an isolated temporary database, but those verification outputs are never displayed as dashboard results.

## Selection summary

| Role | File | Source | Records | Attributes | Coverage |
| --- | --- | --- | ---: | ---: | --- |
| Historical prepared growth panel | `historical_economic_growth_kdd_dataset.csv` | Prepared from World Bank WDI official series and project macroeconomic metadata (copy of `data/processed/ml/economic_growth_ml_dataset_raw.csv`) | 11,250 | 18 | 214 countries, 1961–2025 |
| Inflation | `world_bank_inflation_FP.CPI.TOTL.ZG.csv` | World Bank World Development Indicators, indicator `FP.CPI.TOTL.ZG` | 266 entity rows | 70 columns (4 metadata + 66 years) | 266 entities, 1960–2025; 11,545 non-missing values |
| Private-sector credit | `world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv` | World Bank World Development Indicators, indicator `FS.AST.PRVT.GD.ZS` | 266 entity rows | 70 columns (4 metadata + 66 years) | 266 entities, 1960–2025; 9,956 non-missing values |

All three files are stored in `data/reference/` and their SHA-256 fingerprints are:

| File | SHA-256 |
| --- | --- |
| `historical_economic_growth_kdd_dataset.csv` | `4195d673a487a166c554cdc31257cb408cf9a8d8bc0bf68db64763f44d5c384e` |
| `world_bank_inflation_FP.CPI.TOTL.ZG.csv` | `da40493a9c5c4a7c3c6cb123089906ae9e86486387dba9a3841207f8c2cf5780` |
| `world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv` | `1486b0f505dbf83b1f5e1f1b57c344792884354080bc5aff988dc40653bffaaf` |

The two WDI CSV files were downloaded from the official World Bank API CSV endpoints and have a World Bank "Last Updated Date" header of 2026-12-16. The historical panel is the prepared project dataset already used to develop and verify the classification and Apriori workflows; placing a byte-identical copy in `data/reference/` makes the dashboard's official upload contract explicit and preserves exact reproduction of the verified development outputs.

## Dataset 1: Historical economic growth country-year panel

- **Official upload file:** `data/reference/historical_economic_growth_kdd_dataset.csv`
- **Prepared project source:** `data/processed/ml/economic_growth_ml_dataset_raw.csv`
- **Preparation script:** `scripts/prepare_ml_dataset.py`
- **Primary underlying World Bank WDI indicators and direct download URLs:**
  - GDP growth (annual %), `NY.GDP.MKTP.KD.ZG`: <https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv>
  - Inflation, consumer prices (annual %), `FP.CPI.TOTL.ZG`: <https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv>
  - Domestic credit to private sector (% of GDP), `FS.AST.PRVT.GD.ZS`: <https://api.worldbank.org/v2/en/indicator/FS.AST.PRVT.GD.ZS?downloadformat=csv>
  - Additional lagged features come from the project's World Bank WDI master metadata/panel (`data/raw/ml_training/global_worldbank_wdi_master.parquet`, prepared in the earlier dataset-preparation task): unemployment rate, exports as % of GDP, real interest rate, log GDP per capita, and population growth.
- **Description:** One row per individual country and year. The outcome is current-year real GDP growth (`gdp_growth_pct`). The binary classification target is Positive Growth (`gdp_growth_pct > 0`, target = 1) versus Zero/Negative Growth (`gdp_growth_pct <= 0`, target = 0). Eight lagged predictors use year t-1 values: prior GDP growth, prior inflation, prior private-sector credit, prior unemployment, prior exports, prior real interest rate, prior log GDP per capita, and prior population growth.
- **Attributes (18):**
  - Identifiers/context: `country_code`, `country_name`, `region`, `income_group`, `year`
  - Outcome and target: `gdp_growth_pct`, `target`, `target_label`
  - Lagged predictors: `growth_lag1_pct`, `inflation_lag1_pct`, `credit_lag1_pct_gdp`, `unemployment_lag1_pct`, `exports_lag1_pct_gdp`, `real_interest_lag1_pct`, `log_gdp_per_capita_lag1`, `population_growth_lag1_pct`
  - Feature-availability and split metadata: `n_observed_lag_features`, `split`
- **Class and split counts:** 9,279 Positive Growth rows (82.48%) and 1,971 Zero/Negative Growth rows (17.52%). Chronological splits: training 7,307 rows (year ≤ 2006), validation 2,085 rows (2007–2016), test 1,858 rows (year ≥ 2017).
- **Why selected:** It is the large historical panel required for classification evaluation and association-rule mining. It contains no duplicate country-year keys, covers 214 individual countries over 1961–2025, includes the exact eight-feature schema consumed by the saved classification preprocessing pipeline/models, and contains the five lagged indicators plus outcome used by the established Apriori methodology. Reusing the prepared panel as the official historical file preserves the verified research methodology without leakage or arbitrary methodology changes.
- **Relationship to the other two datasets:** It supplies current-year real GDP growth for integration, the classification outcome and lagged features, and lagged inflation/credit columns that are independently cross-checked against the uploaded official WDI series (year t-1 official value vs year t historical lag column). The full-history official inflation and credit series provide current-year values that are not present as standalone columns in the prepared panel; they are integrated with the historical data on `Country Code`/`country_code` and `Year`/`year`.
- **Content validation:** Required 18-column schema, at least 5,000 rows, at least 150 countries, unique country-year keys, valid three-letter country codes, 1961–2020+ coverage, binary target values with consistent target labels and outcome sign, non-missing identifiers, valid split values, and at least three observed lag features per usable row. Validation reads content, not the filename.

## Dataset 2: World Bank inflation series

- **Official upload file:** `data/reference/world_bank_inflation_FP.CPI.TOTL.ZG.csv`
- **Source:** World Bank World Development Indicators (WDI), indicator `FP.CPI.TOTL.ZG` — "Inflation, consumer prices (annual %)".
- **Direct download URL:** <https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv>
- **Source organization (WDI metadata):** International Financial Statistics database, International Monetary Fund (IMF).
- **Description:** Consumer-price inflation measured as the annual percentage change in the cost of a fixed or periodically updated basket of goods and services. The file is the standard WDI wide CSV with a multi-row preamble, a header row containing `Country Name`, `Country Code`, `Indicator Name`, `Indicator Code`, and one column per year.
- **Records and attributes:** 266 entity rows and 70 columns (4 metadata columns plus 66 year columns, 1960–2025). There are 11,545 non-missing numeric indicator values across the entity-year matrix; missing values (`..`) are preserved as missing and remain NULL in warehouse/mart facts.
- **Why selected:** It is an official, reputable, full-history macroeconomic series directly relevant to economic growth and financial conditions. It covers a long historical window and a broad entity list, supports current-year integration with GDP growth, and matches one of the lagged predictors used by the saved classifier and Apriori methodology. Its content is independently validated by indicator code, entity count, year coverage, unique entity codes, and non-missing value count.
- **Relationship to the other two datasets:** Joins to the historical panel and credit series on `Country Code` and `Year`. The historical panel's `inflation_lag1_pct` is cross-checked against this series at year t-1; 8,779 observed pairs match exactly in the official verification run (0 mismatches; 2,471 missing pairs reported separately).

## Dataset 3: World Bank domestic credit to private sector

- **Official upload file:** `data/reference/world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv`
- **Source:** World Bank World Development Indicators (WDI), indicator `FS.AST.PRVT.GD.ZS` — "Domestic credit to private sector (% of GDP)".
- **Direct download URL:** <https://api.worldbank.org/v2/en/indicator/FS.AST.PRVT.GD.ZS?downloadformat=csv>
- **Source organizations (WDI metadata):** International Financial Statistics database, International Monetary Fund (IMF); World Development Indicators Database, World Bank; National Accounts data files, OECD.
- **Description:** Financial resources provided to the private sector by financial corporations as a percentage of GDP, including loans, purchases of non-equity securities, trade credits, and other accounts receivable. Standard WDI wide CSV structure with the same preamble and metadata columns as the inflation file.
- **Records and attributes:** 266 entity rows and 70 columns (4 metadata columns plus 66 year columns, 1960–2025). There are 9,956 non-missing numeric indicator values; missing values remain NULL in the integrated warehouse/mart facts.
- **Why selected:** It is an official full-history indicator of financial depth and private-sector credit conditions, directly relevant to growth analysis and to interpreting business/economic patterns. It integrates cleanly with the other two datasets and provides current-year credit values to complement the historical lagged credit predictor.
- **Relationship to the other two datasets:** Joins on `Country Code` and `Year`; the historical panel's `credit_lag1_pct_gdp` is cross-checked against this series at year t-1. In the official verification run, 7,456 observed pairs match exactly (0 mismatches; 3,794 missing pairs reported separately).

## What is intentionally not one of the three uploads

The separate official World Bank GDP growth WDI file (`NY.GDP.MKTP.KD.ZG`, URL <https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv>) is already incorporated into the prepared historical panel as current-year GDP growth and as the lagged prior-growth predictor. Uploading it as a separate fourth/alternate file would duplicate a role and change the verified workflow. The validator explicitly rejects this indicator with an explanation when it appears in place of one of the three required datasets.

## Compatibility and integration

- **Common keys:** World Bank `Country Code` and `Year` in the two WDI files; `country_code` and `year` in the historical prepared panel. The transformation stage normalizes these to `Country Code` and `Year`.
- **Integrated analytical table:** One entity-year row with measures `GDP Growth`, `Inflation`, and `Private Sector Credit`. In the official execution it produces 14,328 rows covering 1960–2025 with no duplicate keys and missing values retained as NULL.
- **Warehouse and data mart:** The warehouse preserves the uploaded historical cleaned panel and both raw WDI files in staging tables plus `dim_country`, `dim_year`, and `fact_economic_indicators`. The Economic Analysis Data Mart is a separate SQLite database with `Dim_Year`, `Dim_Country` (classified as Country/Aggregate/Unknown), `Fact_Economic_Indicators`, primary/foreign keys, and country/aggregate views. All database records come from the current successful execution.

## Upload validation behavior

Validation identifies each file's role from content: the historical panel by its required column schema and profile; WDI files by preamble/header structure and `Indicator Code`. It accepts renamed files when their contents match, rejects unsupported indicators and malformed files with specific errors, and requires exactly the three valid roles before enabling processing. Replacing any uploaded file changes the content signature, immediately clears prior results, empties the warehouse/mart tables, and requires validation and processing again.
