# Development-Time KDD Verification Report

- Execution ID: `development-verification-20261228T102230Z`
- Generated (UTC): `2026-12-28T10:22:30.755471+00:00`
- Overall result: **PASSED**

This verification runs the upload-driven KDD engine in an isolated temporary SQLite/artifact directory on copies of the three official datasets in `data/reference/`. It does not populate the project warehouse/mart used by the dashboard, does not modify `models/` or `data/reference/`, and its outputs are stored only under `docs/verification/` for development verification.

## Checks

| Check | Result |
| --- | --- |
| `saved_models_reloaded` | `True` |
| `saved_models_reused_without_retraining` | `True` |
| `apriori_executed_on_uploaded_data` | `True` |
| `classification_reproduced` | `True` |
| `association_reproduced` | `True` |
| `data_quality_reproduced` | `True` |
| `lag_cross_checks_passed` | `True` |
| `integrated_rows` | `14328` |
| `warehouse_fact_rows` | `14328` |
| `mart_fact_rows` | `14328` |
| `database_integrity` | `True` |
| `interpretation_dynamic` | `True` |
| `zero_python_warnings` | `True` |
| `reference_artifacts_unchanged` | `True` |
| `reference_hashes_match_documentation` | `True` |

## Classification reproduction

- Decision Tree validation: accuracy 0.7962, balanced accuracy 0.6614, macro F1 0.6563
- Decision Tree test: accuracy 0.7164, balanced accuracy 0.5755, macro F1 0.5679
- Saved model retrained during execution: `False`
- Saved model reuse only: `True`

## Association rule generation

- Frequent itemsets generated: 998
- Rules generated: 2970
- Outcome-consequent rules: 428
- Filtered ranked rules: 227
- Apriori executed on uploaded data: `True`
- Saved reference rules loaded: `False`
- Maximum absolute difference vs reference rules (support/confidence/lift): `{'support': 0.0, 'confidence': 0.0, 'lift': 0.0}`

## Data quality, integration, and databases

- Historical rows: 11250 raw / 11250 usable; countries: 214; years: 1961–2025
- Historical feature outlier cells/rows: 3454 / 2906
- Lag cross-check matches: inflation 8779 observed pairs, 0 mismatches; private-sector credit 7456 observed pairs, 0 mismatches
- Integrated entity-year rows: 14328
- Warehouse fact rows: 14328; Data Mart fact rows: 14328
- Integrity: duplicate fact keys 0, warehouse orphan country/year keys 0/0, mart FK violations 0

## Preserved verification outputs

- `docs/verification/verification_summary.json`
- `docs/verification/execution_summary.json`
- `docs/verification/historical_missing_values.csv`
- `docs/verification/historical_feature_outliers.csv`
- `docs/verification/classification_metrics.csv`
- `docs/verification/classification_test_predictions.csv`
- `docs/verification/association_filtered_rules.csv`
- `docs/verification/association_report.json`

## Dynamic interpretation summary

- The uploaded historical panel contains 11,250 raw rows across 214 countries (1961–2025); 11,250 rows remained usable after validation (0 unusable, 0.00%).
- Duplicate country-year rows detected: 0; rows with fewer than 3 observed lagged predictors excluded: 0; label/outcome inconsistencies: 0; recomputed chronological split mismatches: 0.
- Saved Decision Tree model reused without retraining: validation accuracy 0.7962, balanced accuracy 0.6614, macro F1 0.6563; test accuracy 0.7164, balanced accuracy 0.5755, macro F1 0.5679.
- Majority baseline (majority class learned from the current training split: Positive Growth) test macro F1 0.4490 and balanced accuracy 0.5000; the model's minority-class (Zero/Negative Growth) test recall is 0.3517 versus baseline 0.0000.
- Negative/Zero: 3 filtered rule(s); top-ranked: Prior_GDP_Growth=Negative/Zero & Private_Credit=Low -> GDP_Growth_Outcome=Negative/Zero (support 1.78%, confidence 39.3%, lift 2.85, N=72).
- Low Positive: 101 filtered rule(s); top-ranked: Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium -> GDP_Growth_Outcome=Low Positive (support 3.52%, confidence 80.7%, lift 1.87, N=142).
