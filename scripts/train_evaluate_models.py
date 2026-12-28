"""Train, tune, and evaluate GDP-growth classification models.

Baseline: majority class from the training split.
Models: DecisionTreeClassifier and RandomForestClassifier with class_weight="balanced".
Hyperparameters and model selection use only training + validation data; the test split
is evaluated once, after model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
META_COLS = ["country_code", "year", "split", "target", "target_label", "gdp_growth_pct"]
CLASS_LABELS = {0: "Zero/Negative Growth", 1: "Positive Growth"}
CLASS_NAMES = [CLASS_LABELS[0], CLASS_LABELS[1]]
POSITIVE_CLASS = 1
ZERO_NEG_CLASS = 0
SELECTION_METRIC = "macro_f1"
SELECTION_TIEBREAKERS = ["balanced_accuracy", "zero_negative_f1", "accuracy"]
MODEL_NAME_ORDER = ["decision_tree", "random_forest"]

RAW_FEATURES = [
    "growth_lag1_pct",
    "inflation_lag1_pct",
    "credit_lag1_pct_gdp",
    "unemployment_lag1_pct",
    "exports_lag1_pct_gdp",
    "real_interest_lag1_pct",
    "log_gdp_per_capita_lag1",
    "population_growth_lag1_pct",
]

FEATURE_EXPLANATIONS = {
    "growth_lag1_pct": "Previous-year real GDP growth: captures growth persistence and business-cycle momentum.",
    "inflation_lag1_pct": "Previous-year consumer-price inflation: captures prior macroeconomic instability and price pressure.",
    "credit_lag1_pct_gdp": "Previous-year domestic credit to the private sector (% GDP): captures financial depth and credit conditions.",
    "unemployment_lag1_pct": "Previous-year unemployment: captures labor-market slack and demand conditions.",
    "exports_lag1_pct_gdp": "Previous-year exports (% GDP): captures trade openness and external-demand exposure.",
    "real_interest_lag1_pct": "Previous-year real interest rate: captures monetary and financing conditions.",
    "log_gdp_per_capita_lag1": "Log previous-year GDP per capita: captures income and development level.",
    "population_growth_lag1_pct": "Previous-year population growth: captures demographic pressure and domestic demand growth.",
    "missingindicator": "Indicates that the prior-year raw value was missing and was median-imputed from training data; reflects systematic data-availability patterns.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True, help="Directory with prepared splits and pipeline")
    parser.add_argument("--pipeline", required=True, help="Path to fitted preprocessing_pipeline.joblib")
    parser.add_argument("--output-dir", required=True, help="Directory for trained models and evaluation artifacts")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def fnum(x):
    return float(x)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cr_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cr_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    return {
        "accuracy": fnum(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": fnum(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": fnum(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "weighted_f1": fnum(f1_score(y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0)),
        "macro_precision": fnum(precision.mean()),
        "macro_recall": fnum(recall.mean()),
        "zero_negative_growth": {
            "precision": fnum(precision[0]),
            "recall": fnum(recall[0]),
            "f1": fnum(f1[0]),
            "support": int(support[0]),
        },
        "positive_growth": {
            "precision": fnum(precision[1]),
            "recall": fnum(recall[1]),
            "f1": fnum(f1[1]),
            "support": int(support[1]),
        },
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "order": "rows=true [Zero/Negative Growth, Positive Growth], cols=pred [Zero/Negative Growth, Positive Growth]",
            "matrix": cm.tolist(),
            "true_zero_negative_pred_zero_negative": int(cm[0][0]),
            "true_zero_negative_pred_positive": int(cm[0][1]),
            "true_positive_pred_zero_negative": int(cm[1][0]),
            "true_positive_pred_positive": int(cm[1][1]),
        },
        "classification_report_dict": cr_dict,
        "classification_report_text": cr_text,
    }


def selection_metrics(y_true, y_pred) -> dict:
    m = compute_metrics(y_true, y_pred)
    return {
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "macro_f1": m["macro_f1"],
        "zero_negative_f1": m["zero_negative_growth"]["f1"],
        "zero_negative_recall": m["zero_negative_growth"]["recall"],
        "zero_negative_precision": m["zero_negative_growth"]["precision"],
        "positive_f1": m["positive_growth"]["f1"],
    }


def selection_key(row: dict) -> tuple:
    return (
        -row["macro_f1"],
        -row["balanced_accuracy"],
        -row["zero_negative_f1"],
        -row["accuracy"],
    )


def param_grid_to_records(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def run_grid(
    model_name: str,
    estimator_factory,
    grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
) -> tuple[dict, pd.DataFrame, object]:
    records = []
    fitted_models = []
    for idx, params in enumerate(param_grid_to_records(grid)):
        model = estimator_factory(params, seed)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        metrics = selection_metrics(y_val, val_pred)
        records.append(
            {
                "model": model_name,
                "candidate_index": idx,
                **params,
                **{f"val_{k}": v for k, v in metrics.items()},
            }
        )
        fitted_models.append((params, model, metrics))
    results = pd.DataFrame(records)
    results["rank"] = results.sort_values(
        by=["val_macro_f1", "val_balanced_accuracy", "val_zero_negative_f1", "val_accuracy", "candidate_index"],
        ascending=[False, False, False, False, True],
    ).index.map(
        {orig_idx: rank + 1 for rank, orig_idx in enumerate(
            results.sort_values(
                by=["val_macro_f1", "val_balanced_accuracy", "val_zero_negative_f1", "val_accuracy", "candidate_index"],
                ascending=[False, False, False, False, True],
            ).index
        )}
    )
    best_row = results.loc[results["rank"] == 1].iloc[0].to_dict()
    best_idx = int(best_row["candidate_index"])
    best_params, best_model, _ = fitted_models[best_idx]
    return best_row, results, best_params, best_model


def add_importance_rows(feature_names: list[str], importances: np.ndarray, model_name: str) -> pd.DataFrame:
    rows = []
    for f, imp in zip(feature_names, importances):
        is_missing = f.startswith("missingindicator_")
        base = f[len("missingindicator_"):] if is_missing else f
        explanation = (
            FEATURE_EXPLANATIONS["missingindicator"]
            if is_missing
            else FEATURE_EXPLANATIONS.get(base, "")
        )
        rows.append(
            {
                "model": model_name,
                "feature": f,
                "base_feature": base,
                "feature_kind": "missingness_indicator" if is_missing else "economic_feature",
                "importance": float(imp),
                "rank": 0,
                "explanation": explanation,
            }
        )
    df = pd.DataFrame(rows).sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def md_table(rows: list[dict], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        vals = []
        for c in columns:
            v = row.get(c, "")
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.4f}")
            elif v is None:
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    processed_dir = Path(args.processed_dir)
    pipeline_path = Path(args.pipeline)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    # 1. Load and verify prepared splits and pipeline
    raw_train = pd.read_csv(processed_dir / "train_raw.csv")
    raw_val = pd.read_csv(processed_dir / "validation_raw.csv")
    raw_test = pd.read_csv(processed_dir / "test_raw.csv")
    train = pd.read_csv(processed_dir / "train_processed.csv")
    val = pd.read_csv(processed_dir / "validation_processed.csv")
    test = pd.read_csv(processed_dir / "test_processed.csv")

    pipeline = joblib.load(pipeline_path)
    pipeline_features = list(pipeline.get_feature_names_out())
    processed_feature_cols_train = [c for c in train.columns if c not in META_COLS]
    processed_feature_cols_val = [c for c in val.columns if c not in META_COLS]
    processed_feature_cols_test = [c for c in test.columns if c not in META_COLS]

    if not (processed_feature_cols_train == processed_feature_cols_val == processed_feature_cols_test == pipeline_features):
        raise ValueError("Feature columns are inconsistent across processed splits and preprocessing pipeline")

    feature_names = processed_feature_cols_train
    if len(feature_names) != 16 or any(c in feature_names for c in ["target", "target_label", "gdp_growth_pct"]):
        raise ValueError("Unexpected processed feature schema or target leakage in feature columns")

    # Label mapping checks and missing value checks
    for name, df in [("train", train), ("validation", val), ("test", test)]:
        if df.isna().any().any():
            raise ValueError(f"Processed {name} split contains missing values")
        if set(df["target"].unique()) != {0, 1}:
            raise ValueError(f"Processed {name} split target values are not binary 0/1")
        observed_map = df.groupby("target")["target_label"].unique().to_dict()
        if any(set(observed_map[k]) != {CLASS_LABELS[k]} for k in [0, 1]):
            raise ValueError(f"Target label mapping mismatch in {name} split")

    pipeline_consistency = {}
    for name, raw_df, proc_df in [("train", raw_train, train), ("validation", raw_val, val), ("test", raw_test, test)]:
        transformed = pipeline.transform(raw_df[RAW_FEATURES])
        matches = bool(np.allclose(transformed, proc_df[feature_names].to_numpy(), atol=1e-10))
        if not matches:
            raise ValueError(f"Saved preprocessing pipeline does not reproduce {name} processed features")
        pipeline_consistency[name] = {
            "rows": int(len(proc_df)),
            "pipeline_reproduces_processed": matches,
            "processed_missing_cells": int(proc_df[feature_names].isna().sum().sum()),
            "processed_finite": bool(np.isfinite(proc_df[feature_names].to_numpy()).all()),
        }

    split_sizes = {
        "train": int(len(train)),
        "validation": int(len(val)),
        "test": int(len(test)),
    }
    if split_sizes != {"train": 7307, "validation": 2085, "test": 1858}:
        raise ValueError(f"Unexpected split sizes: {split_sizes}")

    X_train, y_train = train[feature_names], train["target"].astype(int)
    X_val, y_val = val[feature_names], val["target"].astype(int)
    X_test, y_test = test[feature_names], test["target"].astype(int)

    data_check = {
        "processed_dir": str(processed_dir),
        "split_sizes": split_sizes,
        "split_years": {
            name: {
                "min": int(df["year"].min()),
                "max": int(df["year"].max()),
                "countries": int(df["country_code"].nunique()),
            }
            for name, df in [("train", train), ("validation", val), ("test", test)]
        },
        "class_counts": {
            name: {
                CLASS_LABELS[0]: int((df["target"] == 0).sum()),
                CLASS_LABELS[1]: int((df["target"] == 1).sum()),
            }
            for name, df in [("train", train), ("validation", val), ("test", test)]
        },
        "feature_columns": feature_names,
        "raw_feature_columns": RAW_FEATURES,
        "n_features": len(feature_names),
        "pipeline_steps": [step[0] for step in pipeline.steps],
        "pipeline_sha256": sha256_file(pipeline_path),
        "pipeline_feature_names_match_processed": True,
        "pipeline_consistency": pipeline_consistency,
        "target_mapping": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "test_used_for_selection": False,
    }

    # 2. Majority-class baseline (majority class learned from training only)
    majority_class = int(y_train.value_counts().idxmax())
    majority_count = int(y_train.value_counts().max())
    baseline_val_pred = np.full(len(y_val), majority_class, dtype=int)
    baseline_test_pred = np.full(len(y_test), majority_class, dtype=int)
    baseline_metrics = {
        "majority_class": majority_class,
        "majority_class_label": CLASS_LABELS[majority_class],
        "train_majority_count": majority_count,
        "train_rows": int(len(y_train)),
        "validation": compute_metrics(y_val, baseline_val_pred),
        "test": compute_metrics(y_test, baseline_test_pred),
    }

    # 3. Hyperparameter grids (class weighting enabled; no resampling)
    dt_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 7, 10, 15, None],
        "min_samples_split": [2, 10, 25],
        "min_samples_leaf": [1, 5, 10, 20],
        "class_weight": ["balanced"],
    }
    rf_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 8, 12, 16],
        "min_samples_leaf": [1, 3, 5, 10],
        "max_features": ["sqrt", "log2", 0.5],
        "class_weight": ["balanced"],
    }

    def dt_factory(params: dict, rs: int) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(**params, random_state=rs)

    def rf_factory(params: dict, rs: int) -> RandomForestClassifier:
        return RandomForestClassifier(**params, random_state=rs, n_jobs=-1)

    dt_best_row, dt_tuning, dt_best_params, dt_best_from_grid = run_grid(
        "decision_tree", dt_factory, dt_grid, X_train, y_train, X_val, y_val, seed
    )
    rf_best_row, rf_tuning, rf_best_params, rf_best_from_grid = run_grid(
        "random_forest", rf_factory, rf_grid, X_train, y_train, X_val, y_val, seed
    )

    # Refit selected configurations on the training split for clean saved estimators
    dt_model = DecisionTreeClassifier(**dt_best_params, random_state=seed)
    dt_model.fit(X_train, y_train)
    rf_model = RandomForestClassifier(**rf_best_params, random_state=seed, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    dt_val_pred = dt_model.predict(X_val)
    rf_val_pred = rf_model.predict(X_val)
    if not np.array_equal(dt_val_pred, dt_best_from_grid.predict(X_val)):
        raise ValueError("Refit DecisionTree predictions differ from grid-search best model")
    if not np.array_equal(rf_val_pred, rf_best_from_grid.predict(X_val)):
        raise ValueError("Refit RandomForest predictions differ from grid-search best model")

    # Validation-only model selection between the two tuned model families
    val_candidates = {
        "decision_tree": compute_metrics(y_val, dt_val_pred),
        "random_forest": compute_metrics(y_val, rf_val_pred),
    }
    candidate_rank_rows = []
    for name in MODEL_NAME_ORDER:
        m = val_candidates[name]
        candidate_rank_rows.append(
            {
                "model": name,
                "val_macro_f1": m["macro_f1"],
                "val_balanced_accuracy": m["balanced_accuracy"],
                "val_zero_negative_f1": m["zero_negative_growth"]["f1"],
                "val_accuracy": m["accuracy"],
            }
        )
    winner = sorted(
        MODEL_NAME_ORDER,
        key=lambda n: (
            -val_candidates[n]["macro_f1"],
            -val_candidates[n]["balanced_accuracy"],
            -val_candidates[n]["zero_negative_growth"]["f1"],
            -val_candidates[n]["accuracy"],
            MODEL_NAME_ORDER.index(n),
        ),
    )[0]

    # 4. Final test evaluation (only after selection is frozen)
    dt_test_pred = dt_model.predict(X_test)
    rf_test_pred = rf_model.predict(X_test)

    dt_train_pred = dt_model.predict(X_train)
    rf_train_pred = rf_model.predict(X_train)

    model_metrics = {
        "decision_tree": {
            "selected_params": dt_best_params,
            "train": compute_metrics(y_train, dt_train_pred),
            "validation": compute_metrics(y_val, dt_val_pred),
            "test": compute_metrics(y_test, dt_test_pred),
        },
        "random_forest": {
            "selected_params": rf_best_params,
            "train": compute_metrics(y_train, rf_train_pred),
            "validation": compute_metrics(y_val, rf_val_pred),
            "test": compute_metrics(y_test, rf_test_pred),
        },
    }
    winner_metrics = model_metrics[winner]

    # 5. Feature importance
    dt_importance = add_importance_rows(feature_names, dt_model.feature_importances_, "decision_tree")
    rf_importance = add_importance_rows(feature_names, rf_model.feature_importances_, "random_forest")

    # 6. Overfitting diagnostics (train vs validation primarily; test shown for context)
    overfitting = {}
    for model_name in MODEL_NAME_ORDER:
        m = model_metrics[model_name]
        overfitting[model_name] = {
            "train_accuracy": m["train"]["accuracy"],
            "validation_accuracy": m["validation"]["accuracy"],
            "test_accuracy": m["test"]["accuracy"],
            "train_minus_validation_accuracy": m["train"]["accuracy"] - m["validation"]["accuracy"],
            "train_macro_f1": m["train"]["macro_f1"],
            "validation_macro_f1": m["validation"]["macro_f1"],
            "test_macro_f1": m["test"]["macro_f1"],
            "train_minus_validation_macro_f1": m["train"]["macro_f1"] - m["validation"]["macro_f1"],
            "train_zero_negative_f1": m["train"]["zero_negative_growth"]["f1"],
            "validation_zero_negative_f1": m["validation"]["zero_negative_growth"]["f1"],
            "test_zero_negative_f1": m["test"]["zero_negative_growth"]["f1"],
            "train_minus_validation_zero_negative_f1": m["train"]["zero_negative_growth"]["f1"]
            - m["validation"]["zero_negative_growth"]["f1"],
            "train_balanced_accuracy": m["train"]["balanced_accuracy"],
            "validation_balanced_accuracy": m["validation"]["balanced_accuracy"],
            "test_balanced_accuracy": m["test"]["balanced_accuracy"],
        }

    # 7. Save models, metadata, predictions, tuning results, evaluation results
    dt_model_path = output_dir / "decision_tree_best.joblib"
    rf_model_path = output_dir / "random_forest_best.joblib"
    joblib.dump(dt_model, dt_model_path)
    joblib.dump(rf_model, rf_model_path)

    pipeline_copy_path = output_dir / "preprocessing_pipeline_reference.joblib"
    shutil.copy2(pipeline_path, pipeline_copy_path)
    if sha256_file(pipeline_copy_path) != sha256_file(pipeline_path):
        raise ValueError("Copied preprocessing pipeline hash mismatch")

    # Reload verification
    loaded_dt = joblib.load(dt_model_path)
    loaded_rf = joblib.load(rf_model_path)
    reload_checks = {
        "decision_tree_reload_predictions_match_validation": bool(
            np.array_equal(loaded_dt.predict(X_val), dt_val_pred)
        ),
        "decision_tree_reload_predictions_match_test": bool(
            np.array_equal(loaded_dt.predict(X_test), dt_test_pred)
        ),
        "random_forest_reload_predictions_match_validation": bool(
            np.array_equal(loaded_rf.predict(X_val), rf_val_pred)
        ),
        "random_forest_reload_predictions_match_test": bool(
            np.array_equal(loaded_rf.predict(X_test), rf_test_pred)
        ),
        "decision_tree_probabilities_match_validation": bool(
            np.allclose(loaded_dt.predict_proba(X_val), dt_model.predict_proba(X_val), atol=1e-12)
        ),
        "random_forest_probabilities_match_validation": bool(
            np.allclose(loaded_rf.predict_proba(X_val), rf_model.predict_proba(X_val), atol=1e-12)
        ),
    }
    if not all(reload_checks.values()):
        raise ValueError(f"Reload verification failed: {reload_checks}")

    def prob_positive(model, X):
        classes = list(model.classes_)
        idx = classes.index(POSITIVE_CLASS)
        return model.predict_proba(X)[:, idx]

    def build_predictions(split_df, baseline_pred, split_name):
        out = split_df[
            ["country_code", "year", "target", "target_label", "gdp_growth_pct"]
        ].reset_index(drop=True).copy()
        out["split"] = split_name
        out["baseline_pred"] = baseline_pred
        out["baseline_pred_label"] = [CLASS_LABELS[int(p)] for p in baseline_pred]
        if split_name == "validation":
            dt_p, rf_p = dt_val_pred, rf_val_pred
        elif split_name == "test":
            dt_p, rf_p = dt_test_pred, rf_test_pred
        else:
            raise ValueError(split_name)
        dt_prob = prob_positive(dt_model, X_val if split_name == "validation" else X_test)
        rf_prob = prob_positive(rf_model, X_val if split_name == "validation" else X_test)
        out["decision_tree_pred"] = dt_p
        out["decision_tree_pred_label"] = [CLASS_LABELS[int(p)] for p in dt_p]
        out["decision_tree_prob_positive"] = dt_prob
        out["random_forest_pred"] = rf_p
        out["random_forest_pred_label"] = [CLASS_LABELS[int(p)] for p in rf_p]
        out["random_forest_prob_positive"] = rf_prob
        return out

    pred_val_df = build_predictions(val, baseline_val_pred, "validation")
    pred_test_df = build_predictions(test, baseline_test_pred, "test")
    pred_val_df.to_csv(output_dir / "predictions_validation.csv", index=False)
    pred_test_df.to_csv(output_dir / "predictions_test.csv", index=False)

    dt_tuning_out = dt_tuning.copy()
    rf_tuning_out = rf_tuning.copy()
    dt_tuning_out.to_csv(output_dir / "tuning_results_decision_tree.csv", index=False)
    rf_tuning_out.to_csv(output_dir / "tuning_results_random_forest.csv", index=False)

    dt_importance.to_csv(output_dir / "feature_importance_decision_tree.csv", index=False)
    rf_importance.to_csv(output_dir / "feature_importance_random_forest.csv", index=False)

    # Comparison table rows
    comparison_rows = []

    def add_comparison_row(model_name, split_name, m):
        comparison_rows.append(
            {
                "model": model_name,
                "split": split_name,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "positive_precision": m["positive_growth"]["precision"],
                "positive_recall": m["positive_growth"]["recall"],
                "positive_f1": m["positive_growth"]["f1"],
                "zero_negative_precision": m["zero_negative_growth"]["precision"],
                "zero_negative_recall": m["zero_negative_growth"]["recall"],
                "zero_negative_f1": m["zero_negative_growth"]["f1"],
                "true_zero_pred_zero": m["confusion_matrix"]["true_zero_negative_pred_zero_negative"],
                "true_zero_pred_positive": m["confusion_matrix"]["true_zero_negative_pred_positive"],
                "true_positive_pred_zero": m["confusion_matrix"]["true_positive_pred_zero_negative"],
                "true_positive_pred_positive": m["confusion_matrix"]["true_positive_pred_positive"],
            }
        )

    add_comparison_row("baseline_majority", "validation", baseline_metrics["validation"])
    add_comparison_row("baseline_majority", "test", baseline_metrics["test"])
    for model_name in MODEL_NAME_ORDER:
        for split_name in ["train", "validation", "test"]:
            add_comparison_row(model_name, split_name, model_metrics[model_name][split_name])
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(output_dir / "metrics_comparison.csv", index=False)

    # Classification reports text
    cr_lines = []
    cr_lines.append("MAJORITY-CLASS BASELINE — VALIDATION\n")
    cr_lines.append(baseline_metrics["validation"]["classification_report_text"] + "\n")
    cr_lines.append("MAJORITY-CLASS BASELINE — TEST\n")
    cr_lines.append(baseline_metrics["test"]["classification_report_text"] + "\n")
    for model_name in MODEL_NAME_ORDER:
        for split_name in ["train", "validation", "test"]:
            cr_lines.append(f"{model_name.upper()} — {split_name.upper()}\n")
            cr_lines.append(model_metrics[model_name][split_name]["classification_report_text"] + "\n")
    (output_dir / "classification_reports.txt").write_text("\n".join(cr_lines), encoding="utf-8")

    # Feature metadata JSON
    definitions = []
    dataset_report_path = processed_dir / "dataset_report.json"
    if dataset_report_path.exists():
        with open(dataset_report_path, encoding="utf-8") as f:
            dataset_report = json.load(f)
        definitions = dataset_report.get("features", {}).get("feature_definitions", [])
    feature_metadata = {
        "raw_lagged_economic_features": RAW_FEATURES,
        "model_input_features": feature_names,
        "n_model_input_features": len(feature_names),
        "feature_notes": {
            "economic_features_first_8": "First 8 columns are the imputed and StandardScaler-transformed lagged predictors.",
            "missing_indicators_next_8": "Final 8 columns are StandardScaler-transformed missing indicators learned on the training split.",
            "feature_order_must_be_preserved": True,
        },
        "class_labels": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "positive_class_id": POSITIVE_CLASS,
        "zero_negative_class_id": ZERO_NEG_CLASS,
        "positive_class_definition": "GDP growth > 0",
        "zero_negative_class_definition": "GDP growth <= 0",
        "dataset_feature_definitions": definitions,
        "feature_explanations": FEATURE_EXPLANATIONS,
    }
    with open(output_dir / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(feature_metadata), f, indent=2, ensure_ascii=False)

    # Model config JSON
    model_config = {
        "created_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "script": "scripts/train_evaluate_models.py",
        "random_state": seed,
        "test_used_for_selection": False,
        "selection_metric": SELECTION_METRIC,
        "selection_tiebreakers": SELECTION_TIEBREAKERS,
        "selection_rule": "Highest validation macro F1; tie-break by validation balanced accuracy, then validation Zero/Negative F1, then validation accuracy, then fixed model-name order.",
        "class_weight": "balanced",
        "resampling": "none",
        "probability_threshold": 0.5,
        "decision_rule": "Predict Positive Growth when predicted probability of Positive Growth >= 0.5, otherwise Zero/Negative Growth (default sklearn predict).",
        "class_labels": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "feature_names": feature_names,
        "raw_feature_columns": RAW_FEATURES,
        "n_features": len(feature_names),
        "preprocessing_pipeline": {
            "source_path": str(pipeline_path),
            "copied_reference_path": str(pipeline_copy_path),
            "sha256": sha256_file(pipeline_path),
            "note": "Fitted previously on training data only; loaded and verified to reproduce all processed splits. Models take its 16 processed feature columns in exact order.",
        },
        "baseline": {
            "majority_class": majority_class,
            "majority_class_label": CLASS_LABELS[majority_class],
            "majority_class_source": "training split only",
        },
        "models": {
            "decision_tree": {
                "model_path": str(dt_model_path),
                "selected_params": dt_best_params,
                "grid_size": int(len(dt_tuning)),
                "selected_validation_rank": int(dt_best_row["rank"]),
                "selected_validation_metrics": {
                    k: dt_best_row[k] for k in dt_best_row if k.startswith("val_")
                },
            },
            "random_forest": {
                "model_path": str(rf_model_path),
                "selected_params": rf_best_params,
                "grid_size": int(len(rf_tuning)),
                "selected_validation_rank": int(rf_best_row["rank"]),
                "selected_validation_metrics": {
                    k: rf_best_row[k] for k in rf_best_row if k.startswith("val_")
                },
            },
        },
        "selected_model_based_on_validation": winner,
        "versions": {
            "python": __import__("sys").version,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "data_check": data_check,
    }
    with open(output_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(model_config), f, indent=2, ensure_ascii=False)

    evaluation_results = {
        "created_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "data_check": data_check,
        "baseline_majority": baseline_metrics,
        "model_selection": {
            "selection_metric": SELECTION_METRIC,
            "selection_tiebreakers": SELECTION_TIEBREAKERS,
            "test_used_for_selection": False,
            "validation_candidates": candidate_rank_rows,
            "selected_model_based_on_validation": winner,
        },
        "models": model_metrics,
        "overfitting_diagnostics": overfitting,
        "feature_importance": {
            "decision_tree": dt_importance.to_dict(orient="records"),
            "random_forest": rf_importance.to_dict(orient="records"),
        },
        "reload_verification": reload_checks,
        "prediction_threshold": 0.5,
        "artifacts": {
            "decision_tree_model": str(dt_model_path),
            "random_forest_model": str(rf_model_path),
            "model_config": str(output_dir / "model_config.json"),
            "feature_metadata": str(output_dir / "feature_metadata.json"),
            "evaluation_results": str(output_dir / "evaluation_results.json"),
            "metrics_comparison": str(output_dir / "metrics_comparison.csv"),
            "classification_reports": str(output_dir / "classification_reports.txt"),
            "tuning_results_decision_tree": str(output_dir / "tuning_results_decision_tree.csv"),
            "tuning_results_random_forest": str(output_dir / "tuning_results_random_forest.csv"),
            "feature_importance_decision_tree": str(output_dir / "feature_importance_decision_tree.csv"),
            "feature_importance_random_forest": str(output_dir / "feature_importance_random_forest.csv"),
            "predictions_validation": str(output_dir / "predictions_validation.csv"),
            "predictions_test": str(output_dir / "predictions_test.csv"),
            "preprocessing_pipeline_reference": str(pipeline_copy_path),
            "model_evaluation_report": str(output_dir / "MODEL_EVALUATION_REPORT.md"),
        },
    }
    with open(output_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(evaluation_results), f, indent=2, ensure_ascii=False)

    # 8. Markdown report
    def metric_table_row(label, split_name, m):
        return {
            "model": label,
            "split": split_name,
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "positive_precision": m["positive_growth"]["precision"],
            "positive_recall": m["positive_growth"]["recall"],
            "positive_f1": m["positive_growth"]["f1"],
            "zero_negative_precision": m["zero_negative_growth"]["precision"],
            "zero_negative_recall": m["zero_negative_growth"]["recall"],
            "zero_negative_f1": m["zero_negative_growth"]["f1"],
        }

    eval_rows = [
        metric_table_row("Baseline (majority)", "validation", baseline_metrics["validation"]),
        metric_table_row("Baseline (majority)", "test", baseline_metrics["test"]),
        metric_table_row("Decision Tree", "validation", model_metrics["decision_tree"]["validation"]),
        metric_table_row("Decision Tree", "test", model_metrics["decision_tree"]["test"]),
        metric_table_row("Random Forest", "validation", model_metrics["random_forest"]["validation"]),
        metric_table_row("Random Forest", "test", model_metrics["random_forest"]["test"]),
    ]
    train_eval_rows = [
        metric_table_row("Decision Tree", "train", model_metrics["decision_tree"]["train"]),
        metric_table_row("Random Forest", "train", model_metrics["random_forest"]["train"]),
    ]

    def cm_rows(label, m):
        cm = m["confusion_matrix"]
        return [
            {
                "model": label,
                "true_zero_pred_zero": cm["true_zero_negative_pred_zero_negative"],
                "true_zero_pred_positive": cm["true_zero_negative_pred_positive"],
                "true_positive_pred_zero": cm["true_positive_pred_zero_negative"],
                "true_positive_pred_positive": cm["true_positive_pred_positive"],
            }
        ]

    cm_table = []
    for label, m in [
        ("Baseline — validation", baseline_metrics["validation"]),
        ("Baseline — test", baseline_metrics["test"]),
        ("Decision Tree — validation", model_metrics["decision_tree"]["validation"]),
        ("Decision Tree — test", model_metrics["decision_tree"]["test"]),
        ("Random Forest — validation", model_metrics["random_forest"]["validation"]),
        ("Random Forest — test", model_metrics["random_forest"]["test"]),
    ]:
        cm_table.extend(cm_rows(label, m))

    overfit_rows = []
    for name in MODEL_NAME_ORDER:
        o = overfitting[name]
        overfit_rows.append(
            {
                "model": name,
                "train_accuracy": o["train_accuracy"],
                "validation_accuracy": o["validation_accuracy"],
                "test_accuracy": o["test_accuracy"],
                "train_macro_f1": o["train_macro_f1"],
                "validation_macro_f1": o["validation_macro_f1"],
                "test_macro_f1": o["test_macro_f1"],
                "train_minus_val_macro_f1": o["train_minus_validation_macro_f1"],
                "train_zero_negative_f1": o["train_zero_negative_f1"],
                "validation_zero_negative_f1": o["validation_zero_negative_f1"],
                "test_zero_negative_f1": o["test_zero_negative_f1"],
                "train_minus_val_zero_f1": o["train_minus_validation_zero_negative_f1"],
            }
        )

    def importance_top_rows(df: pd.DataFrame, n=10):
        return df.head(n)[
            ["rank", "feature", "feature_kind", "importance", "explanation"]
        ].to_dict(orient="records")

    dt_val = model_metrics["decision_tree"]["validation"]
    rf_val = model_metrics["random_forest"]["validation"]
    dt_test = model_metrics["decision_tree"]["test"]
    rf_test = model_metrics["random_forest"]["test"]
    winner_label = "Decision Tree" if winner == "decision_tree" else "Random Forest"
    winner_test = model_metrics[winner]["test"]
    winner_val = model_metrics[winner]["validation"]
    other = "random_forest" if winner == "decision_tree" else "decision_tree"
    other_label = "Random Forest" if other == "random_forest" else "Decision Tree"

    better_minority_val = (
        "Decision Tree" if dt_val["zero_negative_growth"]["f1"] > rf_val["zero_negative_growth"]["f1"]
        else ("Random Forest" if rf_val["zero_negative_growth"]["f1"] > dt_val["zero_negative_growth"]["f1"] else "tie")
    )
    baseline_val_macro = baseline_metrics["validation"]["macro_f1"]
    baseline_test_macro = baseline_metrics["test"]["macro_f1"]
    winner_improved_val = winner_val["macro_f1"] > baseline_val_macro
    winner_improved_test = winner_test["macro_f1"] > baseline_test_macro

    md = []
    md.append("# Classification Model Evaluation Report — Country GDP Growth\n")
    md.append(f"Prepared (UTC): {model_config['created_at_utc']}\n")
    md.append(
        "This report covers baseline evaluation, train/validation-only tuning, final test evaluation, "
        "model comparison, feature importance, and artifact verification. No oversampling/undersampling was applied, "
        "no test results were used for model selection, the original splits/datasets were not modified, "
        "and the SQLite warehouse, Economic Analysis Data Mart, and Streamlit app were left untouched.\n"
    )
    md.append("## 1. Prepared data verification\n")
    md.append(
        f"- Loaded processed splits and verified feature columns: {len(feature_names)} model columns = "
        f"{len(RAW_FEATURES)} lagged economic features + {len(feature_names) - len(RAW_FEATURES)} missing indicators.\n"
        f"- Split sizes: train {split_sizes['train']:,}, validation {split_sizes['validation']:,}, test {split_sizes['test']:,}.\n"
        f"- Years: train 1961–2006, validation 2007–2016, test 2017–2025.\n"
        f"- Feature columns identical and in identical order across all splits and matching `preprocessing_pipeline.get_feature_names_out()`: True.\n"
        f"- Pipeline loaded from `{pipeline_path}` (steps: {', '.join(data_check['pipeline_steps'])}); the saved pipeline reproduced all processed features exactly on train, validation, and test splits.\n"
        f"- Processed splits contain 0 missing values; all processed feature values are finite; target values are binary 0/1 with labels "
        f"0 = `{CLASS_LABELS[0]}`, 1 = `{CLASS_LABELS[1]}`.\n\n"
    )
    md.append(md_table(
        [
            {"split": split_name, "rows": split_sizes[split_name],
             "Zero/Negative Growth": data_check["class_counts"][split_name][CLASS_LABELS[0]],
             "Positive Growth": data_check["class_counts"][split_name][CLASS_LABELS[1]]}
            for split_name in ["train", "validation", "test"]
        ],
        ["split", "rows", "Zero/Negative Growth", "Positive Growth"],
    ) + "\n")

    md.append("## 2. Majority-class baseline\n")
    md.append(
        f"- Majority class learned from training only: class {majority_class} (`{CLASS_LABELS[majority_class]}`), "
        f"{majority_count:,} of {len(y_train):,} training rows.\n"
        f"- Baseline predicts `{CLASS_LABELS[majority_class]}` for every observation. It achieves validation accuracy "
        f"{baseline_metrics['validation']['accuracy']:.4f}, balanced accuracy {baseline_metrics['validation']['balanced_accuracy']:.4f}, "
        f"macro F1 {baseline_metrics['validation']['macro_f1']:.4f}; test accuracy {baseline_metrics['test']['accuracy']:.4f}, "
        f"balanced accuracy {baseline_metrics['test']['balanced_accuracy']:.4f}, macro F1 {baseline_metrics['test']['macro_f1']:.4f}.\n"
        f"- Zero/Negative Growth recall is {baseline_metrics['validation']['zero_negative_growth']['recall']:.4f} on validation and "
        f"{baseline_metrics['test']['zero_negative_growth']['recall']:.4f} on test: the baseline detects no Zero/Negative Growth cases.\n\n"
    )

    md.append("## 3. Tuning and model selection methodology\n")
    md.append(
        f"- Fixed random seed: {seed}. Class weighting: `class_weight='balanced'` for both classifiers. No resampling applied.\n"
        f"- Decision Tree grid: {len(dt_tuning)} candidates (criterion × max_depth × min_samples_split × min_samples_leaf).\n"
        f"- Random Forest grid: {len(rf_tuning)} candidates (n_estimators × max_depth × min_samples_leaf × max_features).\n"
        f"- Each candidate was fit on the training split only and scored on the validation split only. "
        f"Primary selection metric: validation `{SELECTION_METRIC}`; tie-breakers in order: validation balanced accuracy, validation Zero/Negative F1, validation accuracy.\n"
        f"- Selected Decision Tree parameters: `{dt_best_params}`.\n"
        f"- Selected Random Forest parameters: `{rf_best_params}`.\n"
        f"- Model-family winner based on validation only: **{winner_label}**.\n"
        "- The test split was not used for hyperparameter tuning or model-family selection; final test metrics were computed once after selection.\n\n"
    )

    md.append("## 4. Final evaluation results\n\n")
    md.append("### Validation and test comparison\n\n")
    md.append(md_table(eval_rows, [
        "model", "split", "accuracy", "balanced_accuracy", "macro_f1",
        "zero_negative_precision", "zero_negative_recall", "zero_negative_f1",
        "positive_precision", "positive_recall", "positive_f1",
    ]) + "\n")
    md.append("### Training-split metrics (for overfitting context)\n\n")
    md.append(md_table(train_eval_rows, [
        "model", "split", "accuracy", "balanced_accuracy", "macro_f1",
        "zero_negative_precision", "zero_negative_recall", "zero_negative_f1",
        "positive_precision", "positive_recall", "positive_f1",
    ]) + "\n")
    md.append("### Confusion matrices\n\n")
    md.append(md_table(cm_table, [
        "model", "true_zero_pred_zero", "true_zero_pred_positive", "true_positive_pred_zero", "true_positive_pred_positive",
    ]) + "\n")
    md.append(
        "Confusion-matrix order: rows are true classes `[Zero/Negative Growth, Positive Growth]` and columns are predicted classes in the same order. "
        "For Zero/Negative Growth detection, `true_zero_pred_zero` is correct detection and `true_zero_pred_positive` is a miss; "
        "`true_positive_pred_zero` is a false alarm on a positive-growth year.\n\n"
    )
    md.append("### Classification reports\n\n")
    md.append("Full per-class reports are also saved in `classification_reports.txt`.\n\n")
    md.append("```text\n")
    md.append("MAJORITY-CLASS BASELINE — VALIDATION\n")
    md.append(baseline_metrics["validation"]["classification_report_text"])
    md.append("\nMAJORITY-CLASS BASELINE — TEST\n")
    md.append(baseline_metrics["test"]["classification_report_text"])
    md.append("\nDECISION TREE — VALIDATION\n")
    md.append(dt_val["classification_report_text"])
    md.append("\nDECISION TREE — TEST\n")
    md.append(dt_test["classification_report_text"])
    md.append("\nRANDOM FOREST — VALIDATION\n")
    md.append(rf_val["classification_report_text"])
    md.append("\nRANDOM FOREST — TEST\n")
    md.append(rf_test["classification_report_text"])
    md.append("```\n")

    md.append("## 5. Model comparison and interpretation\n\n")
    md.append(
        f"- **Validation-based selection:** {winner_label} was selected as the best model using validation macro F1 "
        f"({winner_val['macro_f1']:.4f} vs {other_label} {model_metrics[other]['validation']['macro_f1']:.4f}), "
        f"with validation balanced accuracy {winner_val['balanced_accuracy']:.4f} vs {model_metrics[other]['validation']['balanced_accuracy']:.4f}.\n"
        f"- **Overall test performance of selected model:** {winner_label} achieved test accuracy {winner_test['accuracy']:.4f}, "
        f"balanced accuracy {winner_test['balanced_accuracy']:.4f}, macro F1 {winner_test['macro_f1']:.4f}, "
        f"Zero/Negative Growth precision {winner_test['zero_negative_growth']['precision']:.4f}, "
        f"recall {winner_test['zero_negative_growth']['recall']:.4f}, and F1 {winner_test['zero_negative_growth']['f1']:.4f}.\n"
        f"- **Zero/Negative Growth detection on validation:** Decision Tree F1 {dt_val['zero_negative_growth']['f1']:.4f} "
        f"(recall {dt_val['zero_negative_growth']['recall']:.4f}); Random Forest F1 {rf_val['zero_negative_growth']['f1']:.4f} "
        f"(recall {rf_val['zero_negative_growth']['recall']:.4f}). On validation, the stronger minority-class F1 model was: {better_minority_val}.\n"
        f"- **Zero/Negative Growth detection on test:** Decision Tree F1 {dt_test['zero_negative_growth']['f1']:.4f} "
        f"(recall {dt_test['zero_negative_growth']['recall']:.4f}); Random Forest F1 {rf_test['zero_negative_growth']['f1']:.4f} "
        f"(recall {rf_test['zero_negative_growth']['recall']:.4f}).\n"
        f"- **Versus majority-class baseline:** validation macro F1 {winner_val['macro_f1']:.4f} vs baseline {baseline_val_macro:.4f} "
        f"({'improved' if winner_improved_val else 'did not improve'}); test macro F1 {winner_test['macro_f1']:.4f} vs baseline {baseline_test_macro:.4f} "
        f"({'improved' if winner_improved_test else 'did not improve'}). The baseline's higher accuracy reflects its majority-class bias and is not evidence of useful minority-class performance.\n"
    )
    md.append("### Overfitting diagnostics\n\n")
    md.append(md_table(overfit_rows, [
        "model", "train_accuracy", "validation_accuracy", "test_accuracy",
        "train_macro_f1", "validation_macro_f1", "test_macro_f1", "train_minus_val_macro_f1",
        "train_zero_negative_f1", "validation_zero_negative_f1", "test_zero_negative_f1", "train_minus_val_zero_f1",
    ]) + "\n")
    md.append(
        "- Large train-versus-validation gaps indicate overfitting. Decision Tree behavior depends strongly on selected depth/minimum-leaf constraints; "
        "Random Forest training metrics are typically higher than validation/test because it averages many deep trees. Test metrics are shown only for context after selection.\n\n"
    )
    md.append("## 6. Feature importance\n\n")
    md.append("### Decision Tree — top 10 features\n\n")
    md.append(md_table(importance_top_rows(dt_importance, 10), ["rank", "feature", "feature_kind", "importance", "explanation"]) + "\n")
    md.append("### Random Forest — top 10 features\n\n")
    md.append(md_table(importance_top_rows(rf_importance, 10), ["rank", "feature", "feature_kind", "importance", "explanation"]) + "\n")
    md.append(
        "Feature importance is impurity-based (`feature_importances_`) on the processed feature columns. "
        "Economic features are the scaled lagged predictors; missingness indicators flag prior-year observations that were imputed with the training median. "
        "High importance for an economic feature means splits on that lagged indicator produce the largest impurity reduction in the fitted trees; "
        "high importance for a missingness indicator means data-availability patterns carry predictive signal and should be interpreted as a proxy for coverage/reporting differences rather than a direct economic causal effect. "
        "Impurity-based importance can be biased toward high-cardinality or skewed variables and does not imply causality. "
        "Full rankings for both models are saved in the two feature-importance CSV files.\n\n"
    )
    md.append("## 7. Limitations\n")
    for lim in [
        "Hyperparameters and the winning model family were selected using a single chronological validation period (2007–2016); a different validation window could change the selected configuration (selection variance).",
        "Validation/test rows are not independent: repeated countries, temporal autocorrelation, and global shocks (e.g., 2008–09, COVID-19 in 2020) affect many rows at once.",
        "Countries overlap across splits; the evaluation does not measure generalization to unseen countries.",
        "The class imbalance is substantial (~82%/18%); balanced class weights improve minority recall but precision-recall trade-offs remain. No resampling, probability-threshold tuning, or cost-sensitive optimization was applied.",
        "Predictions use the default 0.5 probability threshold; a different threshold could change the Zero/Negative recall/precision balance.",
        "Only Decision Tree and Random Forest were compared; no gradient-boosting or regularized linear/logistic baseline was trained in this stage.",
        "Feature importance is model-specific and impurity-based; correlated predictors share or obscure credit, and importance is not causal.",
        "Some early historical years have substantial missingness handled by train-only median imputation plus missing indicators; results may be affected by historical data coverage differences.",
        "Data are historical World Bank/WDI series, including revised estimates and provisional latest-year values; future performance may degrade under structural change.",
    ]:
        md.append(f"- {lim}\n")
    md.append("\n## 8. Saved artifacts and verification\n\n")
    for k, v in evaluation_results["artifacts"].items():
        md.append(f"- `{k}`: `{v}`\n")
    md.append("\n### Reload and consistency checks\n\n")
    for k, v in reload_checks.items():
        md.append(f"- {k}: {v}\n")
    md.append(
        f"- Saved preprocessing pipeline reference SHA-256 matches source: True.\n"
        f"- Test used for selection: False (see model_config.json / evaluation_results.json).\n"
        f"- Resampling or balancing applied: False (class weights only).\n"
    )

    (output_dir / "MODEL_EVALUATION_REPORT.md").write_text("".join(md), encoding="utf-8")

    # Console summary (only after all artifacts saved)
    print("Model training/evaluation complete.")
    print(f"Winner (validation macro F1): {winner_label}")
    print(f"Baseline val/test macro F1: {baseline_val_macro:.4f} / {baseline_test_macro:.4f}")
    for name in MODEL_NAME_ORDER:
        m = model_metrics[name]
        print(
            f"{name}: val macro_f1={m['validation']['macro_f1']:.4f}, bal_acc={m['validation']['balanced_accuracy']:.4f}, "
            f"zero_f1={m['validation']['zero_negative_growth']['f1']:.4f} | "
            f"test macro_f1={m['test']['macro_f1']:.4f}, bal_acc={m['test']['balanced_accuracy']:.4f}, "
            f"zero_f1={m['test']['zero_negative_growth']['f1']:.4f}"
        )
    print("Reload checks:", reload_checks)
    print(f"Report: {output_dir / 'MODEL_EVALUATION_REPORT.md'}")


if __name__ == "__main__":
    main()
