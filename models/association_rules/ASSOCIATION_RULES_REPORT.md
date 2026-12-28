# Association Rule Mining Report — Country GDP Growth Categories
Generated (UTC): 2026-12-28T09:26:41.715288+00:00

This report documents the Apriori association-rule analysis of lagged economic conditions and current-year GDP growth categories. The analysis is descriptive and uses raw, interpretable economic values; no scaled/imputed classifier matrix, classifier output, SQLite warehouse, Economic Analysis Data Mart, or Streamlit code was modified.

## 1. Dataset selection and observation count
- Source: `.tmp_alt\raw_alt.csv` — prepared raw country-year dataset with official real GDP growth, inflation, private-sector credit, and lagged economic indicators in original units.
- Raw prepared dataset: 11,250 rows, 214 individual countries, 1961–2025.
- Aggregate verification: all 214 raw country codes match World Bank metadata entries with non-missing Region and IncomeGroup; aggregate codes present: `[]`. No World Bank regional or economic aggregates are included.
- Selected indicators: five lagged (year t−1) indicators — Prior GDP Growth, Inflation, Private-Sector Credit, Unemployment, and Exports — plus current-year GDP growth as the outcome category.
- Missing-value handling: **complete-case deletion** across the five selected lagged indicators and the outcome. Rows with any missing selected indicator are excluded before threshold calculation; no imputation and no missing-as-Low/Medium/High encoding. Complete-case analysis dataset: **4,045 rows** — 35.96% of raw rows — covering **165 countries** and **1992–2025**. Excluded: 7,205 rows (64.04%).

### Missingness audit on the 11,250 raw rows (before complete-case exclusion)
| Indicator | Raw column | Missing | Missing % | Observed |
| --- | --- | --- | --- | --- |
| Outcome: GDP_Growth_Outcome | gdp_growth_pct | 0 | 0.00% | 11250 |
| Prior_GDP_Growth | growth_lag1_pct | 119 | 1.06% | 11131 |
| Inflation | inflation_lag1_pct | 2469 | 21.95% | 8781 |
| Private_Credit | credit_lag1_pct_gdp | 3794 | 33.72% | 7456 |
| Unemployment | unemployment_lag1_pct | 5097 | 45.31% | 6153 |
| Exports | exports_lag1_pct_gdp | 2488 | 22.12% | 8762 |

## 2. Categorical economic features and discretization thresholds
- Thresholds were fit on the 4,045 complete-case rows only; quantile interpolation is linear.
- GDP growth categories use the economic zero boundary: `GDP Growth <= 0` = **Negative/Zero**, positive growth up to the median of positive growth values = **Low Positive**, and above that median = **High Positive**. This applies to the current-year outcome (`GDP_Growth_Outcome`) and to lagged prior-year GDP growth (`Prior_GDP_Growth`); their thresholds are computed separately from their own positive values.
- Inflation, Private-Sector Credit, Unemployment, and Exports are divided into **Low / Medium / High** at the 33.3rd and 66.7th percentiles of observed complete-case values.
- Boundary and tie handling: comparisons use `<=`, so values exactly equal to a threshold fall in the lower category. Threshold-tie counts are recorded in `discretization_config.json`; no threshold pair was degenerate and no bin was empty. If a quantile threshold were degenerate, the Medium bin would be empty and that would be recorded; no such case occurred.
- Insufficient observations: rows missing any selected indicator were excluded before threshold calculation, so every transaction has exactly one observed category for each of the five lagged indicators and one current-year outcome category. Missing values were never assigned Low, Medium, or High.

| Item group | Source column | Definition | Category rule / thresholds | Complete-case counts |
| --- | --- | --- | --- | --- |
| GDP_Growth_Outcome | gdp_growth_pct | Current-year real GDP growth (annual %), the outcome item | <=0 -> Negative/Zero; (0, 4.1462] -> Low Positive; >4.1462 -> High Positive | Negative/Zero: 559 (13.82%); Low Positive: 1743 (43.09%); High Positive: 1743 (43.09%) |
| Prior_GDP_Growth | growth_lag1_pct | Real GDP growth in year t-1 (annual %) | <=0 -> Negative/Zero; (0, 4.1846] -> Low Positive; >4.1846 -> High Positive | Negative/Zero: 569 (14.07%); Low Positive: 1738 (42.97%); High Positive: 1738 (42.97%) |
| Inflation | inflation_lag1_pct | Consumer-price inflation in year t-1 (annual %) | <=2.3305 -> Low; (2.3305, 5.8243] -> Medium; >5.8243 -> High | Low: 1349 (33.35%); Medium: 1348 (33.33%); High: 1348 (33.33%) |
| Private_Credit | credit_lag1_pct_gdp | Domestic credit to private sector in year t-1 (% of GDP) | <=23.5556 -> Low; (23.5556, 56.8330] -> Medium; >56.8330 -> High | Low: 1349 (33.35%); Medium: 1348 (33.33%); High: 1348 (33.33%) |
| Unemployment | unemployment_lag1_pct | Unemployment in year t-1 (% of labor force) | <=4.2000 -> Low; (4.2000, 8.2100] -> Medium; >8.2100 -> High | Low: 1349 (33.35%); Medium: 1348 (33.33%); High: 1348 (33.33%) |
| Exports | exports_lag1_pct_gdp | Exports of goods and services in year t-1 (% of GDP) | <=25.0909 -> Low; (25.0909, 42.8168] -> Medium; >42.8168 -> High | Low: 1349 (33.35%); Medium: 1348 (33.33%); High: 1348 (33.33%) |

- One-hot transaction matrix: **4,045 transactions × 18 binary item columns** (3 outcome items + 5 indicators × 3 categories = 18 items). Each row contains exactly **6 items** (one outcome + five lagged indicators), zero missing cells.
- Timing distinction: all antecedent items are **lagged year t−1**; the GDP growth outcome item is **current year t**. Current-year GDP growth is never an antecedent, so rules do not restate the target definition.

## 3. Apriori configuration and parameter choices
- Implementation: `mlxtend 0.25.0`, `mlxtend.frequent_patterns.apriori` and `association_rules`; fixed seed `42`; deterministic sorting; no sampling or random split.
- **Minimum support = 0.015** (at least 61 of 4,045 transactions). Rationale: retains patterns supported by ~60+ country-year observations while allowing rare Negative/Zero Growth combinations to appear.
- **Minimum confidence = 0.30**. Rationale: a global floor suited to the imbalanced outcome; 30% confidence for Negative/Zero Growth (base rate 13.82%) already implies lift ≈ 2.17 or higher, while the lift filter removes weak majority-class rules.
- **Minimum lift = 1.20** for meaningful filtered rules. Lift > 1 indicates the consequent is more frequent given the antecedent than its overall base rate; 1.20 removes only marginal associations.
- Rule-generation filters: consequent must be a single GDP growth outcome item; antecedents must not contain any GDP growth outcome item; rules are ranked by lift descending, then confidence, support, shorter antecedent, and lexical order.
- Metrics: **support** = matching transactions / total transactions; **confidence** = matching transactions / antecedent-matching transactions; **lift** = confidence / consequent base rate; `n_observations` = number of transactions matching antecedent and consequent.

### Threshold sensitivity (actual counts)
| Parameter tested | Min support | Min confidence | Frequent itemsets | Generated rules | Final filtered rules | Negative/Zero rules | Low Positive rules | High Positive rules |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| min_support | 0.015 | 0.30 | 1002 | 2974 | 224 | 3 | 98 | 123 |
| min_support | 0.020 | 0.30 | 759 | 2094 | 178 | 0 | 85 | 93 |
| min_support | 0.030 | 0.30 | 545 | 1379 | 106 | 0 | 49 | 57 |
| min_support | 0.050 | 0.30 | 264 | 615 | 50 | 0 | 22 | 28 |
| min_confidence | 0.015 | 0.30 | 1002 | 2974 | 224 | 3 | 98 | 123 |
| min_confidence | 0.015 | 0.40 | 1002 | 1578 | 221 | 0 | 98 | 123 |
| min_confidence | 0.015 | 0.50 | 1002 | 834 | 221 | 0 | 98 | 123 |

Increasing minimum support or confidence reduces the number of frequent itemsets and rules, especially rare Negative/Zero Growth rules; lowering thresholds increases coverage at the cost of more marginal, low-support rules. The selected thresholds keep all 1,002 frequent itemsets manageable and retain interpretable negative-growth rules meeting the minimum support requirement.

## 4. Frequent itemset and rule counts
- Frequent itemsets: **1,002** (by length: 1: 18, 2: 135, 3: 444, 4: 358, 5: 46, 6: 1).
- Generated association rules (confidence ≥ 0.30): **2,974**.
- Rules with a single GDP growth outcome consequent and no outcome antecedent: **428**; after lift ≥ 1.20: **224** filtered, ranked rules.
- Filtered rules by consequent: Negative/Zero: 3; Low Positive: 98; High Positive: 123.

### Top 12 filtered rules overall (ranked by lift)
| Rank | Outcome | Antecedent | Support | N | Confidence | Lift |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Negative/Zero | Prior_GDP_Growth=Negative/Zero & Private_Credit=Low | 1.78% | 72 | 39.34% | 2.847 |
| 2 | Negative/Zero | Inflation=High & Prior_GDP_Growth=Negative/Zero | 1.58% | 64 | 36.16% | 2.616 |
| 3 | Negative/Zero | Prior_GDP_Growth=Negative/Zero & Unemployment=High | 1.83% | 74 | 31.49% | 2.279 |
| 4 | Low Positive | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 3.54% | 143 | 80.79% | 1.875 |
| 5 | Low Positive | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 2.99% | 121 | 77.07% | 1.789 |
| 6 | Low Positive | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Unemployment=Medium | 1.56% | 63 | 76.83% | 1.783 |
| 7 | High Positive | Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium | 1.88% | 76 | 76.77% | 1.782 |
| 8 | Low Positive | Exports=High & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 1.85% | 75 | 76.53% | 1.776 |
| 9 | Low Positive | Exports=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 2.45% | 99 | 75.57% | 1.754 |
| 10 | High Positive | Inflation=Medium & Prior_GDP_Growth=High Positive & Private_Credit=Low & Unemployment=Low | 1.93% | 78 | 75.00% | 1.741 |
| 11 | Low Positive | Exports=Medium & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 1.68% | 68 | 74.73% | 1.734 |
| 12 | Low Positive | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 7.14% | 289 | 74.48% | 1.729 |

### Top rules per outcome (all Negative/Zero rules shown when present)
| Outcome | Within-outcome rank | Antecedent | Support | N | Confidence | Lift |
| --- | --- | --- | --- | --- | --- | --- |
| Negative/Zero | 1 | Prior_GDP_Growth=Negative/Zero & Private_Credit=Low | 1.78% | 72 | 39.34% | 2.847 |
| Negative/Zero | 2 | Inflation=High & Prior_GDP_Growth=Negative/Zero | 1.58% | 64 | 36.16% | 2.616 |
| Negative/Zero | 3 | Prior_GDP_Growth=Negative/Zero & Unemployment=High | 1.83% | 74 | 31.49% | 2.279 |
| Low Positive | 1 | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 3.54% | 143 | 80.79% | 1.875 |
| Low Positive | 2 | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 2.99% | 121 | 77.07% | 1.789 |
| Low Positive | 3 | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Unemployment=Medium | 1.56% | 63 | 76.83% | 1.783 |
| Low Positive | 4 | Exports=High & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 1.85% | 75 | 76.53% | 1.776 |
| Low Positive | 5 | Exports=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 2.45% | 99 | 75.57% | 1.754 |
| Low Positive | 6 | Exports=Medium & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 1.68% | 68 | 74.73% | 1.734 |
| Low Positive | 7 | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 7.14% | 289 | 74.48% | 1.729 |
| Low Positive | 8 | Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 5.78% | 234 | 73.58% | 1.708 |
| High Positive | 1 | Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium | 1.88% | 76 | 76.77% | 1.782 |
| High Positive | 2 | Inflation=Medium & Prior_GDP_Growth=High Positive & Private_Credit=Low & Unemployment=Low | 1.93% | 78 | 75.00% | 1.741 |
| High Positive | 3 | Exports=Medium & Prior_GDP_Growth=High Positive & Private_Credit=Low & Unemployment=Low | 1.71% | 69 | 74.19% | 1.722 |
| High Positive | 4 | Exports=Low & Prior_GDP_Growth=High Positive & Unemployment=Medium | 3.44% | 139 | 73.94% | 1.716 |
| High Positive | 5 | Inflation=High & Prior_GDP_Growth=High Positive & Private_Credit=Low & Unemployment=Medium | 2.00% | 81 | 73.64% | 1.709 |
| High Positive | 6 | Exports=Low & Inflation=Medium & Prior_GDP_Growth=High Positive & Unemployment=Low | 1.63% | 66 | 72.53% | 1.683 |
| High Positive | 7 | Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Private_Credit=Low | 3.44% | 139 | 71.28% | 1.654 |
| High Positive | 8 | Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium | 4.13% | 167 | 71.06% | 1.649 |

## 5. Economic interpretation of strongest patterns
- **Negative/Zero Growth:** 3 filtered rules have Negative/Zero Growth as the consequent; support ranges 1.58%–1.83% (64–74 observations), confidence 31.5%–39.3%, and lift 2.28–2.85. These rules combine prior-year Negative/Zero GDP growth with weak private-sector credit, high inflation, or high unemployment. In the complete-case sample, those combinations are associated with roughly 2.3–2.8 times the base likelihood of Negative/Zero growth. This is consistent with growth persistence and macro-financial stress clustering, but the rules are associations and do not establish that inflation, low credit, or unemployment causes contractions.
- **Low Positive Growth:** 98 filtered rules have Low Positive Growth as the consequent with lift 1.20–1.87; the strongest combines Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium (lift 1.87, confidence 80.8%). Patterns linking prior low-positive growth with high private credit, low inflation, medium unemployment, or medium/high exports describe a moderate-expansion configuration. The highest-ranked Low Positive rule has 2010s accounting for 62.2% of its matching observations (see dominance table), so the pattern is historically situated rather than universal.
- **High Positive Growth:** 123 filtered rules have High Positive Growth as the consequent with lift 1.20–1.78; the strongest combines Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium (lift 1.78, confidence 76.8%). Rules such as prior High Positive growth with low unemployment, low exports, or low/medium private credit suggest strong momentum and labor-market conditions; some combinations are counterintuitive in isolation (for example, low exports or high inflation alongside high prior growth) and reflect distinct growth regimes and small rule cells. They should not be read as causal effects.
- **Metric interpretation:** Support measures how common the joint condition is in the 4,045-row complete-case dataset; confidence measures how often the outcome occurs when the antecedent holds; lift compares that conditional probability with the outcome's overall prevalence. A lift of 2.0 means the outcome is twice as frequent under the antecedent as in the complete-case baseline, not that the antecedent causes the outcome.
- **Redundancy:** Apriori enumerates nested rules (for example, a two-item antecedent and a three-item extension). The filtered table is fully ranked rather than manually pruned; interpretation should focus on representative high-lift/high-support patterns and acknowledge overlap.

## 6. Dominance and concentration diagnostics
- Checked all 224 filtered rules for country and period concentration. Maximum top-country share: **37.7%**; maximum top-decade share: **72.9%**; maximum single-year share: **18.2%**.
- Rules with top-country share >20%: 15; rules with top-decade share >50%: 57. By outcome, max top-country / top-decade shares are: Negative/Zero: 12.5% / 43.2%; Low Positive: 29.9% / 72.9%; High Positive: 37.7% / 59.5%.
- No missing-data pattern appears in any rule because rows with missing selected indicators were excluded before one-hot encoding; missingness is therefore a selection/coverage issue rather than an antecedent item. Complete-case coverage is 35.88% of raw rows and starts in 1992, so results underrepresent earlier years and countries with sparser indicator coverage.
- Top-rule dominance examples:
| Rank | Outcome | Antecedent | N | Countries | Top country | Top decade |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Negative/Zero | Prior_GDP_Growth=Negative/Zero & Private_Credit=Low | 72 | 31 | HTI (11.1%) | 2020s (30.6%) |
| 2 | Negative/Zero | Inflation=High & Prior_GDP_Growth=Negative/Zero | 64 | 34 | HTI (12.5%) | 2020s (28.1%) |
| 3 | Negative/Zero | Prior_GDP_Growth=Negative/Zero & Unemployment=High | 74 | 35 | LBY (9.5%) | 2010s (43.2%) |
| 4 | Low Positive | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 143 | 31 | AUT (8.4%) | 2010s (62.2%) |
| 5 | Low Positive | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 121 | 27 | FRA (14.0%) | 2010s (67.8%) |
| 6 | Low Positive | Exports=Medium & Inflation=Low & Prior_GDP_Growth=Low Positive & Unemployment=Medium | 63 | 23 | DEU (9.5%) | 2010s (49.2%) |
| 7 | High Positive | Exports=Low & Inflation=High & Prior_GDP_Growth=High Positive & Unemployment=Medium | 76 | 23 | IND (14.5%) | 2010s (35.5%) |
| 8 | Low Positive | Exports=High & Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 75 | 17 | AUT (16.0%) | 2010s (68.0%) |
| 9 | Low Positive | Exports=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 99 | 13 | AUS (24.2%) | 2010s (35.4%) |
| 10 | High Positive | Inflation=Medium & Prior_GDP_Growth=High Positive & Private_Credit=Low & Unemployment=Low | 78 | 21 | TZA (16.7%) | 2010s (33.3%) |
| 11 | Low Positive | Exports=Medium & Prior_GDP_Growth=Low Positive & Private_Credit=High & Unemployment=Medium | 68 | 19 | GBR (16.2%) | 2010s (54.4%) |
| 12 | Low Positive | Inflation=Low & Prior_GDP_Growth=Low Positive & Private_Credit=High | 289 | 55 | CHE (8.0%) | 2010s (61.9%) |

## 7. Limitations
- Complete-case deletion retains 4,037 of 11,250 raw rows (35.88%), covering 165 of 214 countries and 1992–2025; missingness is not random and excludes earlier years and countries with incomplete reporting.
- Rules describe lagged associations in the complete-case sample, not causal effects or out-of-sample predictive performance.
- Minimum support 1.5% yields small Negative/Zero rule cells (61–74 observations); conclusions about rare contractions are sensitive to modest data changes.
- Quantile cutoffs are sample-dependent and collapse within-category magnitude, including extreme macroeconomic values in the top categories.
- Apriori produces many nested/overlapping rules; the ranked table includes all filtered rules, and representative rules should be read with the overlap in mind.
- Missing values were excluded rather than encoded as economic levels; no missing-data pattern appears in rule antecedents, but complete-case selection can bias results toward better-reporting economies and later decades.
- Historical WDI values include revisions and provisional latest-year observations; the analysis is descriptive and not integrated into Streamlit.

## 8. Verification results
- `one_hot_rows`: 4045
- `one_hot_columns`: 18
- `one_hot_missing_cells`: 0
- `one_hot_row_sum_equals_expected`: True
- `one_hot_each_row_has_one_outcome`: True
- `all_entities_are_individual_countries`: True
- `aggregate_codes_present`: []
- `missing_values_in_transaction_inputs`: 0
- `duplicate_country_year_rows`: 0
- `no_outcome_item_in_antecedents`: True
- `all_consequents_are_single_outcome`: True
- `all_filtered_rules_meet_thresholds`: True
- `no_current_year_gdp_growth_as_antecedent`: True
- `filtered_metrics_max_abs_error`: 4.440892098500626e-16
- `n_observations_exact_match`: True
- `frequent_itemsets_reload_rows`: 1002
- `all_rules_reload_rows`: 2974
- `filtered_rules_reload_rows`: 224
- `dominance_rows_reload`: 224
- `sensitivity_rows_reload`: 7
- `saved_artifacts_reloadable`: True
- `random_seed`: 42
- `resampling_or_random_split_applied`: False

## 9. Saved artifacts
- Data-preparation script: `models/association_rules/prepare_association_data.py`
- Apriori script: `models/association_rules/run_apriori.py`
- Complete-case transactions and one-hot matrix: `models/association_rules/association_transactions.csv`, `models/association_rules/transactions_one_hot.csv`
- Missingness audit: `models/association_rules/missingness_audit.csv`
- Discretization thresholds/config: `models/association_rules/discretization_config.json`, `models/association_rules/data_preparation_summary.json`
- Apriori configuration: `models/association_rules/apriori_config.json`
- Frequent itemsets: `models/association_rules/frequent_itemsets.csv`
- Generated rules: `models/association_rules/association_rules_all.csv`
- Filtered/ranked rules: `models/association_rules/filtered_ranked_rules.csv`
- Top rules by outcome: `models/association_rules/top_rules_by_outcome.csv`
- Dominance diagnostics: `models/association_rules/rule_dominance_analysis.csv`
- Threshold sensitivity: `models/association_rules/threshold_sensitivity.csv`
- Machine-readable report: `models/association_rules/association_rules_report.json`
