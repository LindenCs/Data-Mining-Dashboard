# Classification Model Evaluation Report — Country GDP Growth
Prepared (UTC): 2026-12-27T23:10:58.856657+00:00
This report covers baseline evaluation, train/validation-only tuning, final test evaluation, model comparison, feature importance, and artifact verification. No oversampling/undersampling was applied, no test results were used for model selection, the original splits/datasets were not modified, and the SQLite warehouse, Economic Analysis Data Mart, and Streamlit app were left untouched.
## 1. Prepared data verification
- Loaded processed splits and verified feature columns: 16 model columns = 8 lagged economic features + 8 missing indicators.
- Split sizes: train 7,307, validation 2,085, test 1,858.
- Years: train 1961–2006, validation 2007–2016, test 2017–2025.
- Feature columns identical and in identical order across all splits and matching `preprocessing_pipeline.get_feature_names_out()`: True.
- Pipeline loaded from `data\processed\ml\preprocessing_pipeline.joblib` (steps: imputer, scaler); the saved pipeline reproduced all processed features exactly on train, validation, and test splits.
- Processed splits contain 0 missing values; all processed feature values are finite; target values are binary 0/1 with labels 0 = `Zero/Negative Growth`, 1 = `Positive Growth`.

| split | rows | Zero/Negative Growth | Positive Growth |
| --- | --- | --- | --- |
| train | 7307 | 1264 | 6043 |
| validation | 2085 | 363 | 1722 |
| test | 1858 | 344 | 1514 |
## 2. Majority-class baseline
- Majority class learned from training only: class 1 (`Positive Growth`), 6,043 of 7,307 training rows.
- Baseline predicts `Positive Growth` for every observation. It achieves validation accuracy 0.8259, balanced accuracy 0.5000, macro F1 0.4523; test accuracy 0.8149, balanced accuracy 0.5000, macro F1 0.4490.
- Zero/Negative Growth recall is 0.0000 on validation and 0.0000 on test: the baseline detects no Zero/Negative Growth cases.

## 3. Tuning and model selection methodology
- Fixed random seed: 42. Class weighting: `class_weight='balanced'` for both classifiers. No resampling applied.
- Decision Tree grid: 144 candidates (criterion × max_depth × min_samples_split × min_samples_leaf).
- Random Forest grid: 96 candidates (n_estimators × max_depth × min_samples_leaf × max_features).
- Each candidate was fit on the training split only and scored on the validation split only. Primary selection metric: validation `macro_f1`; tie-breakers in order: validation balanced accuracy, validation Zero/Negative F1, validation accuracy.
- Selected Decision Tree parameters: `{'criterion': 'gini', 'max_depth': 3, 'min_samples_split': 2, 'min_samples_leaf': 1, 'class_weight': 'balanced'}`.
- Selected Random Forest parameters: `{'n_estimators': 200, 'max_depth': None, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': 'balanced'}`.
- Model-family winner based on validation only: **Decision Tree**.
- The test split was not used for hyperparameter tuning or model-family selection; final test metrics were computed once after selection.

## 4. Final evaluation results

### Validation and test comparison

| model | split | accuracy | balanced_accuracy | macro_f1 | zero_negative_precision | zero_negative_recall | zero_negative_f1 | positive_precision | positive_recall | positive_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (majority) | validation | 0.8259 | 0.5000 | 0.4523 | 0.0000 | 0.0000 | 0.0000 | 0.8259 | 1.0000 | 0.9046 |
| Baseline (majority) | test | 0.8149 | 0.5000 | 0.4490 | 0.0000 | 0.0000 | 0.0000 | 0.8149 | 1.0000 | 0.8980 |
| Decision Tree | validation | 0.7962 | 0.6614 | 0.6563 | 0.4209 | 0.4545 | 0.4371 | 0.8830 | 0.8682 | 0.8755 |
| Decision Tree | test | 0.7164 | 0.5755 | 0.5679 | 0.2847 | 0.3517 | 0.3147 | 0.8444 | 0.7992 | 0.8212 |
| Random Forest | validation | 0.8206 | 0.5707 | 0.5822 | 0.4626 | 0.1873 | 0.2667 | 0.8478 | 0.9541 | 0.8978 |
| Random Forest | test | 0.7944 | 0.5504 | 0.5541 | 0.3733 | 0.1628 | 0.2267 | 0.8314 | 0.9379 | 0.8814 |
### Training-split metrics (for overfitting context)

| model | split | accuracy | balanced_accuracy | macro_f1 | zero_negative_precision | zero_negative_recall | zero_negative_f1 | positive_precision | positive_recall | positive_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | train | 0.7538 | 0.6569 | 0.6304 | 0.3531 | 0.5087 | 0.4169 | 0.8868 | 0.8051 | 0.8440 |
| Random Forest | train | 0.9993 | 0.9996 | 0.9988 | 0.9961 | 1.0000 | 0.9980 | 1.0000 | 0.9992 | 0.9996 |
### Confusion matrices

| model | true_zero_pred_zero | true_zero_pred_positive | true_positive_pred_zero | true_positive_pred_positive |
| --- | --- | --- | --- | --- |
| Baseline — validation | 0 | 363 | 0 | 1722 |
| Baseline — test | 0 | 344 | 0 | 1514 |
| Decision Tree — validation | 165 | 198 | 227 | 1495 |
| Decision Tree — test | 121 | 223 | 304 | 1210 |
| Random Forest — validation | 68 | 295 | 79 | 1643 |
| Random Forest — test | 56 | 288 | 94 | 1420 |
Confusion-matrix order: rows are true classes `[Zero/Negative Growth, Positive Growth]` and columns are predicted classes in the same order. For Zero/Negative Growth detection, `true_zero_pred_zero` is correct detection and `true_zero_pred_positive` is a miss; `true_positive_pred_zero` is a false alarm on a positive-growth year.

### Classification reports

Full per-class reports are also saved in `classification_reports.txt`.

```text
MAJORITY-CLASS BASELINE — VALIDATION
                      precision    recall  f1-score   support

Zero/Negative Growth     0.0000    0.0000    0.0000       363
     Positive Growth     0.8259    1.0000    0.9046      1722

            accuracy                         0.8259      2085
           macro avg     0.4129    0.5000    0.4523      2085
        weighted avg     0.6821    0.8259    0.7471      2085

MAJORITY-CLASS BASELINE — TEST
                      precision    recall  f1-score   support

Zero/Negative Growth     0.0000    0.0000    0.0000       344
     Positive Growth     0.8149    1.0000    0.8980      1514

            accuracy                         0.8149      1858
           macro avg     0.4074    0.5000    0.4490      1858
        weighted avg     0.6640    0.8149    0.7317      1858

DECISION TREE — VALIDATION
                      precision    recall  f1-score   support

Zero/Negative Growth     0.4209    0.4545    0.4371       363
     Positive Growth     0.8830    0.8682    0.8755      1722

            accuracy                         0.7962      2085
           macro avg     0.6520    0.6614    0.6563      2085
        weighted avg     0.8026    0.7962    0.7992      2085

DECISION TREE — TEST
                      precision    recall  f1-score   support

Zero/Negative Growth     0.2847    0.3517    0.3147       344
     Positive Growth     0.8444    0.7992    0.8212      1514

            accuracy                         0.7164      1858
           macro avg     0.5645    0.5755    0.5679      1858
        weighted avg     0.7408    0.7164    0.7274      1858

RANDOM FOREST — VALIDATION
                      precision    recall  f1-score   support

Zero/Negative Growth     0.4626    0.1873    0.2667       363
     Positive Growth     0.8478    0.9541    0.8978      1722

            accuracy                         0.8206      2085
           macro avg     0.6552    0.5707    0.5822      2085
        weighted avg     0.7807    0.8206    0.7879      2085

RANDOM FOREST — TEST
                      precision    recall  f1-score   support

Zero/Negative Growth     0.3733    0.1628    0.2267       344
     Positive Growth     0.8314    0.9379    0.8814      1514

            accuracy                         0.7944      1858
           macro avg     0.6024    0.5504    0.5541      1858
        weighted avg     0.7466    0.7944    0.7602      1858
```
## 5. Model comparison and interpretation

- **Validation-based selection:** Decision Tree was selected as the best model using validation macro F1 (0.6563 vs Random Forest 0.5822), with validation balanced accuracy 0.6614 vs 0.5707.
- **Overall test performance of selected model:** Decision Tree achieved test accuracy 0.7164, balanced accuracy 0.5755, macro F1 0.5679, Zero/Negative Growth precision 0.2847, recall 0.3517, and F1 0.3147.
- **Zero/Negative Growth detection on validation:** Decision Tree F1 0.4371 (recall 0.4545); Random Forest F1 0.2667 (recall 0.1873). On validation, the stronger minority-class F1 model was: Decision Tree.
- **Zero/Negative Growth detection on test:** Decision Tree F1 0.3147 (recall 0.3517); Random Forest F1 0.2267 (recall 0.1628).
- **Versus majority-class baseline:** validation macro F1 0.6563 vs baseline 0.4523 (improved); test macro F1 0.5679 vs baseline 0.4490 (improved). The baseline's higher accuracy reflects its majority-class bias and is not evidence of useful minority-class performance.
### Overfitting diagnostics

| model | train_accuracy | validation_accuracy | test_accuracy | train_macro_f1 | validation_macro_f1 | test_macro_f1 | train_minus_val_macro_f1 | train_zero_negative_f1 | validation_zero_negative_f1 | test_zero_negative_f1 | train_minus_val_zero_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 0.7538 | 0.7962 | 0.7164 | 0.6304 | 0.6563 | 0.5679 | -0.0259 | 0.4169 | 0.4371 | 0.3147 | -0.0202 |
| random_forest | 0.9993 | 0.8206 | 0.7944 | 0.9988 | 0.5822 | 0.5541 | 0.4166 | 0.9980 | 0.2667 | 0.2267 | 0.7314 |
- Large train-versus-validation gaps indicate overfitting. Decision Tree behavior depends strongly on selected depth/minimum-leaf constraints; Random Forest training metrics are typically higher than validation/test because it averages many deep trees. Test metrics are shown only for context after selection.

## 6. Feature importance

### Decision Tree — top 10 features

| rank | feature | feature_kind | importance | explanation |
| --- | --- | --- | --- | --- |
| 1 | growth_lag1_pct | economic_feature | 0.8058 | Previous-year real GDP growth: captures growth persistence and business-cycle momentum. |
| 2 | missingindicator_inflation_lag1_pct | missingness_indicator | 0.0995 | Indicates that the prior-year raw value was missing and was median-imputed from training data; reflects systematic data-availability patterns. |
| 3 | population_growth_lag1_pct | economic_feature | 0.0515 | Previous-year population growth: captures demographic pressure and domestic demand growth. |
| 4 | exports_lag1_pct_gdp | economic_feature | 0.0259 | Previous-year exports (% GDP): captures trade openness and external-demand exposure. |
| 5 | inflation_lag1_pct | economic_feature | 0.0173 | Previous-year consumer-price inflation: captures prior macroeconomic instability and price pressure. |
| 6 | credit_lag1_pct_gdp | economic_feature | 0.0000 | Previous-year domestic credit to the private sector (% GDP): captures financial depth and credit conditions. |
| 7 | unemployment_lag1_pct | economic_feature | 0.0000 | Previous-year unemployment: captures labor-market slack and demand conditions. |
| 8 | real_interest_lag1_pct | economic_feature | 0.0000 | Previous-year real interest rate: captures monetary and financing conditions. |
| 9 | log_gdp_per_capita_lag1 | economic_feature | 0.0000 | Log previous-year GDP per capita: captures income and development level. |
| 10 | missingindicator_growth_lag1_pct | missingness_indicator | 0.0000 | Indicates that the prior-year raw value was missing and was median-imputed from training data; reflects systematic data-availability patterns. |
### Random Forest — top 10 features

| rank | feature | feature_kind | importance | explanation |
| --- | --- | --- | --- | --- |
| 1 | growth_lag1_pct | economic_feature | 0.2324 | Previous-year real GDP growth: captures growth persistence and business-cycle momentum. |
| 2 | population_growth_lag1_pct | economic_feature | 0.1537 | Previous-year population growth: captures demographic pressure and domestic demand growth. |
| 3 | log_gdp_per_capita_lag1 | economic_feature | 0.1522 | Log previous-year GDP per capita: captures income and development level. |
| 4 | inflation_lag1_pct | economic_feature | 0.1070 | Previous-year consumer-price inflation: captures prior macroeconomic instability and price pressure. |
| 5 | exports_lag1_pct_gdp | economic_feature | 0.1038 | Previous-year exports (% GDP): captures trade openness and external-demand exposure. |
| 6 | credit_lag1_pct_gdp | economic_feature | 0.0914 | Previous-year domestic credit to the private sector (% GDP): captures financial depth and credit conditions. |
| 7 | unemployment_lag1_pct | economic_feature | 0.0481 | Previous-year unemployment: captures labor-market slack and demand conditions. |
| 8 | real_interest_lag1_pct | economic_feature | 0.0458 | Previous-year real interest rate: captures monetary and financing conditions. |
| 9 | missingindicator_inflation_lag1_pct | missingness_indicator | 0.0151 | Indicates that the prior-year raw value was missing and was median-imputed from training data; reflects systematic data-availability patterns. |
| 10 | missingindicator_credit_lag1_pct_gdp | missingness_indicator | 0.0126 | Indicates that the prior-year raw value was missing and was median-imputed from training data; reflects systematic data-availability patterns. |
Feature importance is impurity-based (`feature_importances_`) on the processed feature columns. Economic features are the scaled lagged predictors; missingness indicators flag prior-year observations that were imputed with the training median. High importance for an economic feature means splits on that lagged indicator produce the largest impurity reduction in the fitted trees; high importance for a missingness indicator means data-availability patterns carry predictive signal and should be interpreted as a proxy for coverage/reporting differences rather than a direct economic causal effect. Impurity-based importance can be biased toward high-cardinality or skewed variables and does not imply causality. Full rankings for both models are saved in the two feature-importance CSV files.

## 7. Limitations
- Hyperparameters and the winning model family were selected using a single chronological validation period (2007–2016); a different validation window could change the selected configuration (selection variance).
- Validation/test rows are not independent: repeated countries, temporal autocorrelation, and global shocks (e.g., 2008–09, COVID-19 in 2020) affect many rows at once.
- Countries overlap across splits; the evaluation does not measure generalization to unseen countries.
- The class imbalance is substantial (~82%/18%); balanced class weights improve minority recall but precision-recall trade-offs remain. No resampling, probability-threshold tuning, or cost-sensitive optimization was applied.
- Predictions use the default 0.5 probability threshold; a different threshold could change the Zero/Negative recall/precision balance.
- Only Decision Tree and Random Forest were compared; no gradient-boosting or regularized linear/logistic baseline was trained in this stage.
- Feature importance is model-specific and impurity-based; correlated predictors share or obscure credit, and importance is not causal.
- Some early historical years have substantial missingness handled by train-only median imputation plus missing indicators; results may be affected by historical data coverage differences.
- Data are historical World Bank/WDI series, including revised estimates and provisional latest-year values; future performance may degrade under structural change.

## 8. Saved artifacts and verification

- `decision_tree_model`: `models\growth_classification\decision_tree_best.joblib`
- `random_forest_model`: `models\growth_classification\random_forest_best.joblib`
- `model_config`: `models\growth_classification\model_config.json`
- `feature_metadata`: `models\growth_classification\feature_metadata.json`
- `evaluation_results`: `models\growth_classification\evaluation_results.json`
- `metrics_comparison`: `models\growth_classification\metrics_comparison.csv`
- `classification_reports`: `models\growth_classification\classification_reports.txt`
- `tuning_results_decision_tree`: `models\growth_classification\tuning_results_decision_tree.csv`
- `tuning_results_random_forest`: `models\growth_classification\tuning_results_random_forest.csv`
- `feature_importance_decision_tree`: `models\growth_classification\feature_importance_decision_tree.csv`
- `feature_importance_random_forest`: `models\growth_classification\feature_importance_random_forest.csv`
- `predictions_validation`: `models\growth_classification\predictions_validation.csv`
- `predictions_test`: `models\growth_classification\predictions_test.csv`
- `preprocessing_pipeline_reference`: `models\growth_classification\preprocessing_pipeline_reference.joblib`
- `model_evaluation_report`: `models\growth_classification\MODEL_EVALUATION_REPORT.md`

### Reload and consistency checks

- decision_tree_reload_predictions_match_validation: True
- decision_tree_reload_predictions_match_test: True
- random_forest_reload_predictions_match_validation: True
- random_forest_reload_predictions_match_test: True
- decision_tree_probabilities_match_validation: True
- random_forest_probabilities_match_validation: True
- Saved preprocessing pipeline reference SHA-256 matches source: True.
- Test used for selection: False (see model_config.json / evaluation_results.json).
- Resampling or balancing applied: False (class weights only).
