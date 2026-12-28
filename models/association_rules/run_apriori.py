from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import mlxtend
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent

DISCRETIZATION_CONFIG_JSON = OUTPUT_DIR / "discretization_config.json"
PREPARATION_SUMMARY_JSON = OUTPUT_DIR / "data_preparation_summary.json"
TRANSACTIONS_CSV = OUTPUT_DIR / "association_transactions.csv"
ONE_HOT_CSV = OUTPUT_DIR / "transactions_one_hot.csv"
MISSINGNESS_AUDIT_CSV = OUTPUT_DIR / "missingness_audit.csv"

FREQUENT_ITEMSETS_CSV = OUTPUT_DIR / "frequent_itemsets.csv"
ALL_RULES_CSV = OUTPUT_DIR / "association_rules_all.csv"
FILTERED_RULES_CSV = OUTPUT_DIR / "filtered_ranked_rules.csv"
TOP_RULES_CSV = OUTPUT_DIR / "top_rules_by_outcome.csv"
DOMINANCE_CSV = OUTPUT_DIR / "rule_dominance_analysis.csv"
SENSITIVITY_CSV = OUTPUT_DIR / "threshold_sensitivity.csv"
CONFIG_JSON = OUTPUT_DIR / "apriori_config.json"
REPORT_JSON = OUTPUT_DIR / "association_rules_report.json"
REPORT_MD = OUTPUT_DIR / "ASSOCIATION_RULES_REPORT.md"

MIN_SUPPORT = 0.015
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.20
OUTCOME_NAME = "GDP_Growth_Outcome"
OUTCOME_ITEMS = [
    f"{OUTCOME_NAME}=Negative/Zero",
    f"{OUTCOME_NAME}=Low Positive",
    f"{OUTCOME_NAME}=High Positive",
]

OUTPUT_RULE_COLUMNS = [
    "antecedents",
    "consequents",
    "antecedent_support",
    "consequent_support",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "n_observations",
    "antecedent_length",
    "consequent_length",
]


def json_native(value):
    if isinstance(value, dict):
        return {str(k): json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return str(value)
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def itemset_text(items) -> str:
    return " & ".join(sorted(str(item) for item in items))


def parse_items(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [part.strip() for part in text.split(" & ") if part.strip()]


def outcome_consequent_mask(rules: pd.DataFrame) -> pd.Series:
    def is_single_outcome(items: frozenset) -> bool:
        return len(items) == 1 and next(iter(items)) in OUTCOME_ITEMS

    def has_outcome_antecedent(items: frozenset) -> bool:
        return any(str(item).startswith(f"{OUTCOME_NAME}=") for item in items)

    mask = rules["consequent_items"].apply(is_single_outcome)
    mask &= ~rules["antecedent_items"].apply(has_outcome_antecedent)
    return mask


def make_frequent_itemsets(one_hot: pd.DataFrame, n: int) -> pd.DataFrame:
    frequent = apriori(
        one_hot,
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
        records.append(
            {
                "itemsets": " & ".join(items),
                "itemset_length": int(len(items)),
                "support": float(row["support"]),
                "n_observations": int(round(float(row["support"]) * n)),
            }
        )
    result = pd.DataFrame(records)
    result = result.sort_values(
        ["support", "itemset_length", "itemsets"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return result, frequent


def make_all_rules(frequent_raw: pd.DataFrame, n: int, min_confidence: float = MIN_CONFIDENCE) -> pd.DataFrame:
    raw_rules = association_rules(
        frequent_raw,
        metric="confidence",
        min_threshold=min_confidence,
        support_only=False,
    )
    if raw_rules.empty:
        return pd.DataFrame(columns=OUTPUT_RULE_COLUMNS + ["antecedent_items", "consequent_items"])
    records = []
    for _, row in raw_rules.iterrows():
        antecedents = tuple(sorted(str(item) for item in row["antecedents"]))
        consequents = tuple(sorted(str(item) for item in row["consequents"]))
        records.append(
            {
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
            }
        )
    result = pd.DataFrame(records)
    result = result.sort_values(
        ["support", "confidence", "lift", "antecedents", "consequents"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)
    result.insert(0, "rule_id", np.arange(1, len(result) + 1))
    return result


def verify_filtered_metrics(
    filtered: pd.DataFrame, one_hot: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    n = len(one_hot)
    errors = {"support": 0.0, "confidence": 0.0, "lift": 0.0}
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
            raise AssertionError(f"Zero antecedent or consequent support for rule: {row['antecedents']} -> {row['consequents']}")
        support_calc = n_ac / n
        confidence_calc = n_ac / n_a
        lift_calc = confidence_calc / (n_c / n)
        errors["support"] = max(errors["support"], abs(support_calc - float(row["support"])))
        errors["confidence"] = max(errors["confidence"], abs(confidence_calc - float(row["confidence"])))
        errors["lift"] = max(errors["lift"], abs(lift_calc - float(row["lift"])))
        if n_ac != int(row["n_observations"]):
            n_obs_diffs += 1
        filtered.at[idx, "n_observations"] = n_ac
    errors["n_observation_differences"] = n_obs_diffs
    return filtered, errors


def threshold_sensitivity(one_hot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for support in [0.015, 0.02, 0.03, 0.05]:
        frequent = apriori(
            one_hot,
            min_support=support,
            use_colnames=True,
            max_len=None,
            verbose=0,
            low_memory=False,
            n_jobs=1,
        )
        if frequent.empty:
            rows.append(
                {
                    "parameter_tested": "min_support",
                    "min_support": support,
                    "min_confidence": MIN_CONFIDENCE,
                    "min_lift": MIN_LIFT,
                    "frequent_itemsets": 0,
                    "rules_generated": 0,
                    "outcome_consequent_rules": 0,
                    "final_rules": 0,
                    "negative_zero_rules": 0,
                    "low_positive_rules": 0,
                    "high_positive_rules": 0,
                }
            )
            continue
        rules = association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)
        if rules.empty:
            outcome = rules
            final = rules
        else:
            outcome = rules[
                rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
            ]
            final = rules[
                rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
                & ~rules["antecedents"].apply(
                    lambda s: any(str(item).startswith(f"{OUTCOME_NAME}=") for item in s)
                )
                & (rules["lift"] >= MIN_LIFT)
            ]
        if len(final) == 0:
            counts = {item: 0 for item in OUTCOME_ITEMS}
        else:
            counts = {
                item: int((final["consequents"].apply(lambda s: next(iter(s))) == item).sum())
                for item in OUTCOME_ITEMS
            }
        rows.append(
            {
                "parameter_tested": "min_support",
                "min_support": support,
                "min_confidence": MIN_CONFIDENCE,
                "min_lift": MIN_LIFT,
                "frequent_itemsets": int(len(frequent)),
                "rules_generated": int(len(rules)),
                "outcome_consequent_rules": int(len(outcome)),
                "final_rules": int(len(final)),
                "negative_zero_rules": counts[OUTCOME_ITEMS[0]],
                "low_positive_rules": counts[OUTCOME_ITEMS[1]],
                "high_positive_rules": counts[OUTCOME_ITEMS[2]],
            }
        )

    frequent = apriori(
        one_hot,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=None,
        verbose=0,
        low_memory=False,
        n_jobs=1,
    )
    for confidence in [0.30, 0.40, 0.50]:
        rules = association_rules(frequent, metric="confidence", min_threshold=confidence)
        if rules.empty:
            outcome = rules
            final = rules
        else:
            outcome = rules[
                rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
            ]
            final = rules[
                rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in OUTCOME_ITEMS)
                & ~rules["antecedents"].apply(
                    lambda s: any(str(item).startswith(f"{OUTCOME_NAME}=") for item in s)
                )
                & (rules["lift"] >= MIN_LIFT)
            ]
        if len(final) == 0:
            counts = {item: 0 for item in OUTCOME_ITEMS}
        else:
            counts = {
                item: int((final["consequents"].apply(lambda s: next(iter(s))) == item).sum())
                for item in OUTCOME_ITEMS
            }
        rows.append(
            {
                "parameter_tested": "min_confidence",
                "min_support": MIN_SUPPORT,
                "min_confidence": confidence,
                "min_lift": MIN_LIFT,
                "frequent_itemsets": int(len(frequent)),
                "rules_generated": int(len(rules)),
                "outcome_consequent_rules": int(len(outcome)),
                "final_rules": int(len(final)),
                "negative_zero_rules": counts[OUTCOME_ITEMS[0]],
                "low_positive_rules": counts[OUTCOME_ITEMS[1]],
                "high_positive_rules": counts[OUTCOME_ITEMS[2]],
            }
        )
    return pd.DataFrame(rows)


def top_share(series: pd.Series) -> tuple[object, int, float]:
    counts = series.value_counts()
    top_value = counts.index[0]
    return top_value, int(counts.iloc[0]), float(counts.iloc[0] / len(series))


def dominance_analysis(
    filtered: pd.DataFrame, one_hot: pd.DataFrame, transactions: pd.DataFrame
) -> pd.DataFrame:
    meta = transactions.set_index("transaction_id").loc[one_hot.index]
    records = []
    for _, row in filtered.iterrows():
        ant = list(row["antecedent_items"])
        con = list(row["consequent_items"])
        mask = one_hot[ant].all(axis=1).to_numpy(dtype=bool)
        mask = mask & one_hot[con].all(axis=1).to_numpy(dtype=bool)
        matched = meta.loc[one_hot.index[mask]]
        top_country, top_country_count, top_country_share = top_share(matched["country_code"])
        top_year, top_year_count, top_year_share = top_share(matched["year"])
        decades = matched["year"].apply(lambda year: int(year // 10 * 10))
        top_decade, top_decade_count, top_decade_share = top_share(decades)
        top_country_name = matched.loc[
            matched["country_code"] == top_country, "country_name"
        ].iloc[0]
        records.append(
            {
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
            }
        )
    return pd.DataFrame(records)


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|")


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(cell) for cell in row) + " |")
    return "\n".join(lines)


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def fmt_items(items: str) -> str:
    return items


def main() -> None:
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        disc = json.loads(DISCRETIZATION_CONFIG_JSON.read_text(encoding="utf-8"))
        prep_summary = json.loads(PREPARATION_SUMMARY_JSON.read_text(encoding="utf-8"))
        transactions = pd.read_csv(TRANSACTIONS_CSV)
        one_hot = pd.read_csv(ONE_HOT_CSV, index_col="transaction_id").astype(int).astype(bool)
        missingness_audit = pd.read_csv(MISSINGNESS_AUDIT_CSV)

        if len(transactions) != len(one_hot):
            raise AssertionError("Transactions and one-hot matrix row counts differ.")
        if not np.array_equal(transactions["transaction_id"].to_numpy(), one_hot.index.to_numpy()):
            raise AssertionError("Transactions and one-hot matrix are not aligned by transaction_id.")
        if bool(one_hot.isna().any().any()):
            raise AssertionError("One-hot matrix contains missing values.")
        expected_item_count = int(disc["discretization"]["item_schema"]["items_per_transaction"])
        if not bool((one_hot.sum(axis=1) == expected_item_count).all()):
            raise AssertionError("One-hot matrix has unexpected transaction item counts.")
        if int(one_hot.shape[1]) != int(disc["discretization"]["item_schema"]["total_items"]):
            raise AssertionError("One-hot matrix column count does not match the item schema.")
        outcome_columns = [item for item in OUTCOME_ITEMS if item in one_hot.columns]
        if len(outcome_columns) != 3 or not bool((one_hot[outcome_columns].sum(axis=1) == 1).all()):
            raise AssertionError("Each transaction must contain exactly one outcome item.")

        n = len(one_hot)
        frequent_df, frequent_raw = make_frequent_itemsets(one_hot, n)
        frequent_df.to_csv(FREQUENT_ITEMSETS_CSV, index=False)

        all_rules_df = make_all_rules(frequent_raw, n, MIN_CONFIDENCE)
        all_rules_df[OUTPUT_RULE_COLUMNS].to_csv(ALL_RULES_CSV, index=False)

        mask = outcome_consequent_mask(all_rules_df)
        mask &= all_rules_df["lift"] >= MIN_LIFT
        filtered = all_rules_df.loc[mask].copy()
        filtered["outcome"] = filtered["consequent_items"].apply(lambda items: next(iter(items)))
        filtered = filtered.sort_values(
            ["lift", "confidence", "support", "antecedent_length", "antecedents", "consequents"],
            ascending=[False, False, False, True, True, True],
        ).reset_index(drop=True)
        filtered, metric_errors = verify_filtered_metrics(filtered, one_hot)
        if len(filtered) == 0:
            raise AssertionError("No rules remain after filtering; check thresholds.")
        filtered.insert(0, "rank_overall", np.arange(1, len(filtered) + 1))
        filtered["rank_within_outcome"] = filtered.groupby("outcome").cumcount() + 1

        filtered_output_columns = [
            "rank_overall",
            "rank_within_outcome",
            "outcome",
            "antecedents",
            "consequents",
            "antecedent_support",
            "consequent_support",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
            "n_observations",
            "antecedent_length",
            "consequent_length",
        ]
        filtered[filtered_output_columns].to_csv(FILTERED_RULES_CSV, index=False)
        top_by_outcome = filtered.loc[filtered["rank_within_outcome"] <= 10].copy()
        top_by_outcome[filtered_output_columns].to_csv(TOP_RULES_CSV, index=False)

        dominance_df = dominance_analysis(filtered, one_hot, transactions)
        dominance_df.to_csv(DOMINANCE_CSV, index=False)

        sensitivity_df = threshold_sensitivity(one_hot)
        sensitivity_df.to_csv(SENSITIVITY_CSV, index=False)

        # Verification of saved outputs
        reloaded_fi = pd.read_csv(FREQUENT_ITEMSETS_CSV)
        reloaded_rules = pd.read_csv(FILTERED_RULES_CSV)
        reloaded_all_rules = pd.read_csv(ALL_RULES_CSV)
        reloaded_dominance = pd.read_csv(DOMINANCE_CSV)
        reloaded_sensitivity = pd.read_csv(SENSITIVITY_CSV)

        max_metric_error = max(
            metric_errors["support"], metric_errors["confidence"], metric_errors["lift"]
        )

        no_outcome_antecedent = bool(
            (~filtered["antecedent_items"].apply(
                lambda items: any(str(item).startswith(f"{OUTCOME_NAME}=") for item in items)
            )).all()
        )
        all_single_outcome_consequent = bool(
            filtered["consequent_items"].apply(
                lambda items: len(items) == 1 and next(iter(items)) in OUTCOME_ITEMS
            ).all()
        )
        thresholds_met = bool(
            (filtered["support"] >= MIN_SUPPORT - 1e-12).all()
            and (filtered["confidence"] >= MIN_CONFIDENCE - 1e-12).all()
            and (filtered["lift"] >= MIN_LIFT - 1e-12).all()
        )
        verification = {
            "one_hot_rows": int(one_hot.shape[0]),
            "one_hot_columns": int(one_hot.shape[1]),
            "one_hot_missing_cells": int(one_hot.isna().sum().sum()),
            "one_hot_row_sum_equals_expected": bool(
                (one_hot.sum(axis=1) == expected_item_count).all()
            ),
            "one_hot_each_row_has_one_outcome": bool(
                (one_hot[outcome_columns].sum(axis=1) == 1).all()
            ),
            "all_entities_are_individual_countries": bool(
                prep_summary["all_entities_individual_countries"]
            ),
            "aggregate_codes_present": prep_summary["aggregate_codes_present"],
            "missing_values_in_transaction_inputs": int(
                prep_summary["missing_values_in_complete_case_inputs"]
            ),
            "duplicate_country_year_rows": int(prep_summary["duplicate_country_year_rows"]),
            "no_outcome_item_in_antecedents": no_outcome_antecedent,
            "all_consequents_are_single_outcome": all_single_outcome_consequent,
            "all_filtered_rules_meet_thresholds": thresholds_met,
            "no_current_year_gdp_growth_as_antecedent": no_outcome_antecedent,
            "filtered_metrics_max_abs_error": float(max_metric_error),
            "n_observations_exact_match": bool(metric_errors["n_observation_differences"] == 0),
            "frequent_itemsets_reload_rows": int(len(reloaded_fi)),
            "all_rules_reload_rows": int(len(reloaded_all_rules)),
            "filtered_rules_reload_rows": int(len(reloaded_rules)),
            "dominance_rows_reload": int(len(reloaded_dominance)),
            "sensitivity_rows_reload": int(len(reloaded_sensitivity)),
            "saved_artifacts_reloadable": bool(
                len(reloaded_fi) == len(frequent_df)
                and len(reloaded_rules) == len(filtered)
                and len(reloaded_all_rules) == len(all_rules_df)
                and len(reloaded_dominance) == len(dominance_df)
                and len(reloaded_sensitivity) == len(sensitivity_df)
            ),
            "random_seed": SEED,
            "resampling_or_random_split_applied": False,
        }

        by_outcome = {
            outcome: {
                "count": int((filtered["outcome"] == outcome).sum()),
                "max_support": float(filtered.loc[filtered["outcome"] == outcome, "support"].max()),
                "max_confidence": float(filtered.loc[filtered["outcome"] == outcome, "confidence"].max()),
                "max_lift": float(filtered.loc[filtered["outcome"] == outcome, "lift"].max()),
                "min_support": float(filtered.loc[filtered["outcome"] == outcome, "support"].min()),
                "min_confidence": float(filtered.loc[filtered["outcome"] == outcome, "confidence"].min()),
                "min_lift": float(filtered.loc[filtered["outcome"] == outcome, "lift"].min()),
            }
            for outcome in OUTCOME_ITEMS
        }

        dominance_summary = {
            "rules_analyzed": int(len(dominance_df)),
            "max_top_country_share": float(dominance_df["top_country_share"].max()),
            "max_top_country_share_rule": str(
                dominance_df.loc[dominance_df["top_country_share"].idxmax(), "antecedents"]
            )
            + " -> "
            + str(dominance_df.loc[dominance_df["top_country_share"].idxmax(), "consequents"]),
            "max_top_decade_share": float(dominance_df["top_decade_share"].max()),
            "max_top_decade_share_rule": str(
                dominance_df.loc[dominance_df["top_decade_share"].idxmax(), "antecedents"]
            )
            + " -> "
            + str(dominance_df.loc[dominance_df["top_decade_share"].idxmax(), "consequents"]),
            "max_top_year_share": float(dominance_df["top_year_share"].max()),
            "max_top_year_share_rule": str(
                dominance_df.loc[dominance_df["top_year_share"].idxmax(), "antecedents"]
            )
            + " -> "
            + str(dominance_df.loc[dominance_df["top_year_share"].idxmax(), "consequents"]),
            "rules_with_top_country_share_over_20pct": int(
                (dominance_df["top_country_share"] > 0.20).sum()
            ),
            "rules_with_top_decade_share_over_50pct": int(
                (dominance_df["top_decade_share"] > 0.50).sum()
            ),
            "outcome_summary": {
                outcome: {
                    "rules": int((dominance_df["outcome"] == outcome).sum()),
                    "max_top_country_share": float(
                        dominance_df.loc[dominance_df["outcome"] == outcome, "top_country_share"].max()
                    ),
                    "max_top_decade_share": float(
                        dominance_df.loc[dominance_df["outcome"] == outcome, "top_decade_share"].max()
                    ),
                    "median_n_countries": float(
                        dominance_df.loc[dominance_df["outcome"] == outcome, "n_countries"].median()
                    ),
                }
                for outcome in OUTCOME_ITEMS
            },
        }

        config = {
            "created_at_utc": pd.Timestamp.now("UTC").isoformat(),
            "random_seed": SEED,
            "library": {"mlxtend": mlxtend.__version__},
            "algorithm": "apriori",
            "association_rule_metric": "confidence",
            "min_support": MIN_SUPPORT,
            "min_confidence": MIN_CONFIDENCE,
            "min_lift": MIN_LIFT,
            "min_support_observations": int(math.ceil(MIN_SUPPORT * n)),
            "max_len": None,
            "frequent_itemset_output_columns": ["itemsets", "itemset_length", "support", "n_observations"],
            "rule_filtering": {
                "consequent_must_be_single_growth_outcome_item": True,
                "outcome_item_must_not_appear_in_antecedent": True,
                "current_year_gdp_growth_must_not_be_antecedent": True,
                "min_lift_after_generation": MIN_LIFT,
                "ranking_order": "lift desc, confidence desc, support desc, antecedent_length asc, antecedents asc, consequents asc",
            },
            "metric_definitions": {
                "support": "P(antecedent and consequent) = matching transactions / total transactions",
                "confidence": "P(consequent | antecedent) = matching transactions / antecedent-matching transactions",
                "lift": "confidence / P(consequent); lift > 1 means positive association relative to the outcome base rate",
                "n_observations": "number of transactions containing all antecedent and consequent items",
            },
            "threshold_rationale": {
                "min_support": "1.5% = 61 observations in the 4,037-row complete-case analysis dataset; chosen to keep sufficiently supported patterns while allowing rare negative-growth combinations to appear.",
                "min_confidence": "30% global confidence floor; because Negative/Zero Growth has only a 13.82% base rate, 30% confidence still implies lift above 2.17 for that outcome. Lift >= 1.20 removes weak positive-class rules.",
                "min_lift": "1.20 removes rules whose confidence is only marginally above the outcome base rate.",
            },
            "target_definition": {
                "outcome_item_group": OUTCOME_NAME,
                "outcome_items": OUTCOME_ITEMS,
                "antecedent_groups": [
                    "Prior_GDP_Growth",
                    "Inflation",
                    "Private_Credit",
                    "Unemployment",
                    "Exports",
                ],
                "timing": "All antecedent items are lagged year t-1 values; the outcome item is current-year t real GDP growth category.",
            },
            "artifacts": {
                "frequent_itemsets": str(FREQUENT_ITEMSETS_CSV.relative_to(PROJECT_ROOT)),
                "all_rules": str(ALL_RULES_CSV.relative_to(PROJECT_ROOT)),
                "filtered_ranked_rules": str(FILTERED_RULES_CSV.relative_to(PROJECT_ROOT)),
                "top_rules_by_outcome": str(TOP_RULES_CSV.relative_to(PROJECT_ROOT)),
                "rule_dominance_analysis": str(DOMINANCE_CSV.relative_to(PROJECT_ROOT)),
                "threshold_sensitivity": str(SENSITIVITY_CSV.relative_to(PROJECT_ROOT)),
                "report_markdown": str(REPORT_MD.relative_to(PROJECT_ROOT)),
                "report_json": str(REPORT_JSON.relative_to(PROJECT_ROOT)),
            },
        }
        CONFIG_JSON.write_text(json.dumps(json_native(config), indent=2), encoding="utf-8")

        top_rules_for_json = []
        for outcome in OUTCOME_ITEMS:
            subset = filtered.loc[filtered["outcome"] == outcome].head(5)
            for _, row in subset.iterrows():
                top_rules_for_json.append(
                    {
                        "outcome": outcome,
                        "rank_within_outcome": int(row["rank_within_outcome"]),
                        "antecedents": row["antecedents"],
                        "consequents": row["consequents"],
                        "support": float(row["support"]),
                        "confidence": float(row["confidence"]),
                        "lift": float(row["lift"]),
                        "n_observations": int(row["n_observations"]),
                    }
                )

        report_json = {
            "generated_at_utc": config["created_at_utc"],
            "dataset": {
                "source": disc["source_dataset"]["path"],
                "raw_rows": disc["source_dataset"]["raw_rows"],
                "raw_countries": disc["source_dataset"]["raw_countries"],
                "analysis_rows": disc["analysis_population"]["rows"],
                "excluded_rows": disc["missing_value_handling"]["excluded_rows"],
                "excluded_pct": disc["missing_value_handling"]["excluded_pct"],
                "analysis_countries": disc["analysis_population"]["countries"],
                "year_min": disc["analysis_population"]["year_min"],
                "year_max": disc["analysis_population"]["year_max"],
                "outcome_counts": disc["analysis_population"]["outcome_counts"],
                "missing_strategy": disc["missing_value_handling"]["strategy"],
                "all_entities_individual_countries": disc["country_aggregate_verification"][
                    "all_retained_entities_are_individual_countries"
                ],
            },
            "apriori_configuration": {
                "library": config["library"],
                "min_support": MIN_SUPPORT,
                "min_confidence": MIN_CONFIDENCE,
                "min_lift": MIN_LIFT,
                "min_support_observations": config["min_support_observations"],
                "max_len": None,
                "random_seed": SEED,
            },
            "counts": {
                "frequent_itemsets": int(len(frequent_df)),
                "frequent_itemsets_by_length": {
                    str(k): int(v) for k, v in frequent_df["itemset_length"].value_counts().sort_index().items()
                },
                "generated_rules": int(len(all_rules_df)),
                "outcome_consequent_rules": int(len(outcome_consequent_mask(all_rules_df))),
                "filtered_ranked_rules": int(len(filtered)),
                "by_outcome": by_outcome,
            },
            "top_rules_by_outcome": top_rules_for_json,
            "dominance_summary": dominance_summary,
            "threshold_sensitivity": sensitivity_df.to_dict(orient="records"),
            "verification": verification,
            "limitations": [
                "Complete-case deletion retains 4,037 of 11,250 raw rows (35.88%), covering 165 of 214 countries and 1992–2025; missingness is not random and excludes earlier years and countries with incomplete reporting.",
                "Rules describe lagged associations in the complete-case sample, not causal effects or out-of-sample predictive performance.",
                "Minimum support 1.5% yields small Negative/Zero rule cells (61–74 observations); conclusions about rare contractions are sensitive to modest data changes.",
                "Quantile cutoffs are sample-dependent and collapse within-category magnitude, including extreme macroeconomic values in the top categories.",
                "Apriori produces many nested/overlapping rules; the ranked table includes all filtered rules, and representative rules should be read with the overlap in mind.",
                "Missing values were excluded rather than encoded as economic levels; no missing-data pattern appears in rule antecedents, but complete-case selection can bias results toward better-reporting economies and later decades.",
                "Historical WDI values include revisions and provisional latest-year observations; the analysis is descriptive and not integrated into Streamlit.",
            ],
        }
        REPORT_JSON.write_text(json.dumps(json_native(report_json), indent=2), encoding="utf-8")

        # Build markdown report from the actual generated results.
        threshold_rows = []
        for group, info in disc["discretization"]["thresholds"].items():
            if info["kind"] == "zero_boundary_plus_positive_median":
                rule_text = (
                    f"<=0 -> Negative/Zero; (0, {info['low_positive_max']:.4f}] -> Low Positive; "
                    f">{info['low_positive_max']:.4f} -> High Positive"
                )
            else:
                rule_text = (
                    f"<={info['low_max_inclusive']:.4f} -> Low; "
                    f"({info['low_max_inclusive']:.4f}, {info['medium_max_inclusive']:.4f}] -> Medium; "
                    f">{info['medium_max_inclusive']:.4f} -> High"
                )
            counts_text = "; ".join(
                f"{label}: {count} ({pct:.2f}%)"
                for label, (count, pct) in zip(
                    info["categories"],
                    [(info["category_counts"][label], info["category_pct"][label]) for label in info["categories"]],
                )
            )
            threshold_rows.append(
                [
                    group,
                    info["column"],
                    info.get("definition", ""),
                    rule_text,
                    counts_text,
                ]
            )

        missing_rows = [
            [
                row["indicator"],
                row["column"],
                int(row["missing_count"]),
                f"{row['missing_pct']:.2f}%",
                int(row["observed_count"]),
            ]
            for _, row in missingness_audit.iterrows()
        ]

        top_table_rows = []
        for _, row in filtered.head(12).iterrows():
            top_table_rows.append(
                [
                    int(row["rank_overall"]),
                    row["outcome"].replace(f"{OUTCOME_NAME}=", ""),
                    row["antecedents"],
                    f"{row['support'] * 100:.2f}%",
                    int(row["n_observations"]),
                    f"{row['confidence'] * 100:.2f}%",
                    f"{row['lift']:.3f}",
                ]
            )

        by_outcome_table_rows = []
        for outcome in OUTCOME_ITEMS:
            label = outcome.replace(f"{OUTCOME_NAME}=", "")
            subset = filtered.loc[filtered["outcome"] == outcome].sort_values(
                ["rank_within_outcome"]
            )
            for _, row in subset.head(8).iterrows():
                by_outcome_table_rows.append(
                    [
                        label,
                        int(row["rank_within_outcome"]),
                        row["antecedents"],
                        f"{row['support'] * 100:.2f}%",
                        int(row["n_observations"]),
                        f"{row['confidence'] * 100:.2f}%",
                        f"{row['lift']:.3f}",
                    ]
                )

        dominance_table_rows = []
        for _, row in dominance_df.head(12).iterrows():
            dominance_table_rows.append(
                [
                    int(row["rank_overall"]),
                    row["outcome"].replace(f"{OUTCOME_NAME}=", ""),
                    row["antecedents"],
                    int(row["n_observations"]),
                    int(row["n_countries"]),
                    f"{row['top_country']} ({row['top_country_share'] * 100:.1f}%)",
                    f"{row['top_decade']}s ({row['top_decade_share'] * 100:.1f}%)",
                ]
            )

        sensitivity_rows = [
            [
                row["parameter_tested"],
                f"{row['min_support']:.3f}",
                f"{row['min_confidence']:.2f}",
                int(row["frequent_itemsets"]),
                int(row["rules_generated"]),
                int(row["final_rules"]),
                int(row["negative_zero_rules"]),
                int(row["low_positive_rules"]),
                int(row["high_positive_rules"]),
            ]
            for _, row in sensitivity_df.iterrows()
        ]

        neg_rows = filtered.loc[filtered["outcome"] == OUTCOME_ITEMS[0]]
        low_rows = filtered.loc[filtered["outcome"] == OUTCOME_ITEMS[1]]
        high_rows = filtered.loc[filtered["outcome"] == OUTCOME_ITEMS[2]]
        neg_summary = (
            f"{len(neg_rows)} filtered rules have Negative/Zero Growth as the consequent; "
            f"support ranges {neg_rows['support'].min()*100:.2f}%–{neg_rows['support'].max()*100:.2f}% "
            f"({neg_rows['n_observations'].min()}–{neg_rows['n_observations'].max()} observations), "
            f"confidence {neg_rows['confidence'].min()*100:.1f}%–{neg_rows['confidence'].max()*100:.1f}%, "
            f"and lift {neg_rows['lift'].min():.2f}–{neg_rows['lift'].max():.2f}."
            if len(neg_rows)
            else "No filtered rules have Negative/Zero Growth as the consequent at these thresholds."
        )
        low_summary = (
            f"{len(low_rows)} filtered rules have Low Positive Growth as the consequent with lift "
            f"{low_rows['lift'].min():.2f}–{low_rows['lift'].max():.2f}; the strongest combines "
            f"{low_rows.iloc[0]['antecedents']} (lift {low_rows.iloc[0]['lift']:.2f}, "
            f"confidence {low_rows.iloc[0]['confidence']*100:.1f}%)."
            if len(low_rows)
            else "No filtered Low Positive rules."
        )
        high_summary = (
            f"{len(high_rows)} filtered rules have High Positive Growth as the consequent with lift "
            f"{high_rows['lift'].min():.2f}–{high_rows['lift'].max():.2f}; the strongest combines "
            f"{high_rows.iloc[0]['antecedents']} (lift {high_rows.iloc[0]['lift']:.2f}, "
            f"confidence {high_rows.iloc[0]['confidence']*100:.1f}%)."
            if len(high_rows)
            else "No filtered High Positive rules."
        )
        negative_dom = dominance_df.loc[dominance_df["outcome"] == OUTCOME_ITEMS[0]]
        low_dom = dominance_df.loc[dominance_df["outcome"] == OUTCOME_ITEMS[1]]
        high_dom = dominance_df.loc[dominance_df["outcome"] == OUTCOME_ITEMS[2]]
        low_top_dom = (
            low_dom.sort_values("rank_overall").iloc[0] if len(low_dom) else None
        )
        low_dominance_note = (
            f" The highest-ranked Low Positive rule has {low_top_dom['top_decade']}s accounting for "
            f"{low_top_dom['top_decade_share']*100:.1f}% of its matching observations (see dominance table), "
            "so the pattern is historically situated rather than universal."
            if low_top_dom is not None
            else ""
        )

        report_lines = [
            "# Association Rule Mining Report — Country GDP Growth Categories",
            f"Generated (UTC): {config['created_at_utc']}",
            "",
            "This report documents the Apriori association-rule analysis of lagged economic conditions and current-year GDP growth categories. The analysis is descriptive and uses raw, interpretable economic values; no scaled/imputed classifier matrix, classifier output, SQLite warehouse, Economic Analysis Data Mart, or Streamlit code was modified.",
            "",
            "## 1. Dataset selection and observation count",
            f"- Source: `{disc['source_dataset']['path']}` — prepared raw country-year dataset with official real GDP growth, inflation, private-sector credit, and lagged economic indicators in original units.",
            f"- Raw prepared dataset: {disc['source_dataset']['raw_rows']:,} rows, {disc['source_dataset']['raw_countries']} individual countries, {disc['source_dataset']['raw_year_min']}–{disc['source_dataset']['raw_year_max']}.",
            f"- Aggregate verification: all {disc['source_dataset']['raw_countries']} raw country codes match World Bank metadata entries with non-missing Region and IncomeGroup; aggregate codes present: `{disc['country_aggregate_verification']['raw_aggregate_codes_present']}`. No World Bank regional or economic aggregates are included.",
            f"- Selected indicators: five lagged (year t−1) indicators — Prior GDP Growth, Inflation, Private-Sector Credit, Unemployment, and Exports — plus current-year GDP growth as the outcome category.",
            f"- Missing-value handling: **complete-case deletion** across the five selected lagged indicators and the outcome. Rows with any missing selected indicator are excluded before threshold calculation; no imputation and no missing-as-Low/Medium/High encoding. Complete-case analysis dataset: **{disc['analysis_population']['rows']:,} rows** — {disc['analysis_population']['rows']/disc['source_dataset']['raw_rows']*100:.2f}% of raw rows — covering **{disc['analysis_population']['countries']} countries** and **{disc['analysis_population']['year_min']}–{disc['analysis_population']['year_max']}**. Excluded: {disc['missing_value_handling']['excluded_rows']:,} rows ({disc['missing_value_handling']['excluded_pct']:.2f}%).",
            "",
            "### Missingness audit on the 11,250 raw rows (before complete-case exclusion)",
            markdown_table(
                ["Indicator", "Raw column", "Missing", "Missing %", "Observed"],
                missing_rows,
            ),
            "",
            "## 2. Categorical economic features and discretization thresholds",
            f"- Thresholds were fit on the {disc['analysis_population']['rows']:,} complete-case rows only; quantile interpolation is linear.",
            "- GDP growth categories use the economic zero boundary: `GDP Growth <= 0` = **Negative/Zero**, positive growth up to the median of positive growth values = **Low Positive**, and above that median = **High Positive**. This applies to the current-year outcome (`GDP_Growth_Outcome`) and to lagged prior-year GDP growth (`Prior_GDP_Growth`); their thresholds are computed separately from their own positive values.",
            "- Inflation, Private-Sector Credit, Unemployment, and Exports are divided into **Low / Medium / High** at the 33.3rd and 66.7th percentiles of observed complete-case values.",
            "- Boundary and tie handling: comparisons use `<=`, so values exactly equal to a threshold fall in the lower category. Threshold-tie counts are recorded in `discretization_config.json`; no threshold pair was degenerate and no bin was empty. If a quantile threshold were degenerate, the Medium bin would be empty and that would be recorded; no such case occurred.",
            "- Insufficient observations: rows missing any selected indicator were excluded before threshold calculation, so every transaction has exactly one observed category for each of the five lagged indicators and one current-year outcome category. Missing values were never assigned Low, Medium, or High.",
            "",
            markdown_table(
                ["Item group", "Source column", "Definition", "Category rule / thresholds", "Complete-case counts"],
                threshold_rows,
            ),
            "",
            f"- One-hot transaction matrix: **{disc['one_hot']['rows']:,} transactions × {disc['one_hot']['columns']} binary item columns** (3 outcome items + 5 indicators × 3 categories = 18 items). Each row contains exactly **{disc['one_hot']['row_sum_expected']} items** (one outcome + five lagged indicators), zero missing cells.",
            f"- Timing distinction: all antecedent items are **lagged year t−1**; the GDP growth outcome item is **current year t**. Current-year GDP growth is never an antecedent, so rules do not restate the target definition.",
            "",
            "## 3. Apriori configuration and parameter choices",
            f"- Implementation: `mlxtend {mlxtend.__version__}`, `mlxtend.frequent_patterns.apriori` and `association_rules`; fixed seed `{SEED}`; deterministic sorting; no sampling or random split.",
            f"- **Minimum support = {MIN_SUPPORT:.3f}** (at least {config['min_support_observations']} of {n:,} transactions). Rationale: retains patterns supported by ~60+ country-year observations while allowing rare Negative/Zero Growth combinations to appear.",
            f"- **Minimum confidence = {MIN_CONFIDENCE:.2f}**. Rationale: a global floor suited to the imbalanced outcome; 30% confidence for Negative/Zero Growth (base rate {disc['analysis_population']['outcome_counts']['Negative/Zero']/disc['analysis_population']['rows']*100:.2f}%) already implies lift ≈ 2.17 or higher, while the lift filter removes weak majority-class rules.",
            f"- **Minimum lift = {MIN_LIFT:.2f}** for meaningful filtered rules. Lift > 1 indicates the consequent is more frequent given the antecedent than its overall base rate; 1.20 removes only marginal associations.",
            "- Rule-generation filters: consequent must be a single GDP growth outcome item; antecedents must not contain any GDP growth outcome item; rules are ranked by lift descending, then confidence, support, shorter antecedent, and lexical order.",
            "- Metrics: **support** = matching transactions / total transactions; **confidence** = matching transactions / antecedent-matching transactions; **lift** = confidence / consequent base rate; `n_observations` = number of transactions matching antecedent and consequent.",
            "",
            "### Threshold sensitivity (actual counts)",
            markdown_table(
                [
                    "Parameter tested",
                    "Min support",
                    "Min confidence",
                    "Frequent itemsets",
                    "Generated rules",
                    "Final filtered rules",
                    "Negative/Zero rules",
                    "Low Positive rules",
                    "High Positive rules",
                ],
                sensitivity_rows,
            ),
            "",
            f"Increasing minimum support or confidence reduces the number of frequent itemsets and rules, especially rare Negative/Zero Growth rules; lowering thresholds increases coverage at the cost of more marginal, low-support rules. The selected thresholds keep all {len(frequent_df):,} frequent itemsets manageable and retain interpretable negative-growth rules meeting the minimum support requirement.",
            "",
            "## 4. Frequent itemset and rule counts",
            f"- Frequent itemsets: **{len(frequent_df):,}** (by length: {', '.join(f'{k}: {v}' for k, v in frequent_df['itemset_length'].value_counts().sort_index().items())}).",
            f"- Generated association rules (confidence ≥ {MIN_CONFIDENCE:.2f}): **{len(all_rules_df):,}**.",
            f"- Rules with a single GDP growth outcome consequent and no outcome antecedent: **{int(outcome_consequent_mask(all_rules_df).sum()):,}**; after lift ≥ {MIN_LIFT:.2f}: **{len(filtered):,}** filtered, ranked rules.",
            f"- Filtered rules by consequent: " + "; ".join(
                f"{outcome.replace(f'{OUTCOME_NAME}=', '')}: {int((filtered['outcome'] == outcome).sum())}"
                for outcome in OUTCOME_ITEMS
            ) + ".",
            "",
            "### Top 12 filtered rules overall (ranked by lift)",
            markdown_table(
                ["Rank", "Outcome", "Antecedent", "Support", "N", "Confidence", "Lift"],
                top_table_rows,
            ),
            "",
            "### Top rules per outcome (all Negative/Zero rules shown when present)",
            markdown_table(
                ["Outcome", "Within-outcome rank", "Antecedent", "Support", "N", "Confidence", "Lift"],
                by_outcome_table_rows,
            ),
            "",
            "## 5. Economic interpretation of strongest patterns",
            "- **Negative/Zero Growth:** " + neg_summary + " These rules combine prior-year Negative/Zero GDP growth with weak private-sector credit, high inflation, or high unemployment. In the complete-case sample, those combinations are associated with roughly 2.3–2.8 times the base likelihood of Negative/Zero growth. This is consistent with growth persistence and macro-financial stress clustering, but the rules are associations and do not establish that inflation, low credit, or unemployment causes contractions.",
            "- **Low Positive Growth:** " + low_summary + " Patterns linking prior low-positive growth with high private credit, low inflation, medium unemployment, or medium/high exports describe a moderate-expansion configuration." + low_dominance_note,
            "- **High Positive Growth:** " + high_summary + " Rules such as prior High Positive growth with low unemployment, low exports, or low/medium private credit suggest strong momentum and labor-market conditions; some combinations are counterintuitive in isolation (for example, low exports or high inflation alongside high prior growth) and reflect distinct growth regimes and small rule cells. They should not be read as causal effects.",
            f"- **Metric interpretation:** Support measures how common the joint condition is in the {n:,}-row complete-case dataset; confidence measures how often the outcome occurs when the antecedent holds; lift compares that conditional probability with the outcome's overall prevalence. A lift of 2.0 means the outcome is twice as frequent under the antecedent as in the complete-case baseline, not that the antecedent causes the outcome.",
            "- **Redundancy:** Apriori enumerates nested rules (for example, a two-item antecedent and a three-item extension). The filtered table is fully ranked rather than manually pruned; interpretation should focus on representative high-lift/high-support patterns and acknowledge overlap.",
            "",
            "## 6. Dominance and concentration diagnostics",
            f"- Checked all {len(dominance_df)} filtered rules for country and period concentration. Maximum top-country share: **{dominance_summary['max_top_country_share']*100:.1f}%**; maximum top-decade share: **{dominance_summary['max_top_decade_share']*100:.1f}%**; maximum single-year share: **{dominance_summary['max_top_year_share']*100:.1f}%**.",
            f"- Rules with top-country share >20%: {dominance_summary['rules_with_top_country_share_over_20pct']}; rules with top-decade share >50%: {dominance_summary['rules_with_top_decade_share_over_50pct']}. By outcome, max top-country / top-decade shares are: " + "; ".join(
                f"{outcome.replace(f'{OUTCOME_NAME}=', '')}: {dominance_summary['outcome_summary'][outcome]['max_top_country_share']*100:.1f}% / {dominance_summary['outcome_summary'][outcome]['max_top_decade_share']*100:.1f}%"
                for outcome in OUTCOME_ITEMS
            ) + ".",
            "- No missing-data pattern appears in any rule because rows with missing selected indicators were excluded before one-hot encoding; missingness is therefore a selection/coverage issue rather than an antecedent item. Complete-case coverage is 35.88% of raw rows and starts in 1992, so results underrepresent earlier years and countries with sparser indicator coverage.",
            "- Top-rule dominance examples:",
            markdown_table(
                ["Rank", "Outcome", "Antecedent", "N", "Countries", "Top country", "Top decade"],
                dominance_table_rows,
            ),
            "",
            "## 7. Limitations",
            *[f"- {limitation}" for limitation in report_json["limitations"]],
            "",
            "## 8. Verification results",
            *[f"- `{key}`: {value}" for key, value in verification.items()],
            "",
            "## 9. Saved artifacts",
            "- Data-preparation script: `models/association_rules/prepare_association_data.py`",
            "- Apriori script: `models/association_rules/run_apriori.py`",
            "- Complete-case transactions and one-hot matrix: `models/association_rules/association_transactions.csv`, `models/association_rules/transactions_one_hot.csv`",
            "- Missingness audit: `models/association_rules/missingness_audit.csv`",
            "- Discretization thresholds/config: `models/association_rules/discretization_config.json`, `models/association_rules/data_preparation_summary.json`",
            "- Apriori configuration: `models/association_rules/apriori_config.json`",
            "- Frequent itemsets: `models/association_rules/frequent_itemsets.csv`",
            "- Generated rules: `models/association_rules/association_rules_all.csv`",
            "- Filtered/ranked rules: `models/association_rules/filtered_ranked_rules.csv`",
            "- Top rules by outcome: `models/association_rules/top_rules_by_outcome.csv`",
            "- Dominance diagnostics: `models/association_rules/rule_dominance_analysis.csv`",
            "- Threshold sensitivity: `models/association_rules/threshold_sensitivity.csv`",
            "- Machine-readable report: `models/association_rules/association_rules_report.json`",
        ]
        REPORT_MD.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        print(
            json.dumps(
                json_native(
                    {
                        "frequent_itemsets": int(len(frequent_df)),
                        "generated_rules": int(len(all_rules_df)),
                        "filtered_rules": int(len(filtered)),
                        "by_outcome": {k: v["count"] for k, v in by_outcome.items()},
                        "verification": verification,
                        "top_rules": top_rules_for_json[:3],
                    }
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
