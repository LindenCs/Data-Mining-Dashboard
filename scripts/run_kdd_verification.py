"""Development-time verification of the complete KDD workflow.

This script is intentionally separate from the Streamlit dashboard. It runs
the pipeline on copies of the three official reference datasets in an isolated
temporary database/artifact directory, compares outputs against the saved
reference development artifacts under models/, and writes a verification
report under docs/verification/. It never writes development results into the
project warehouse/mart databases and never modifies models/ or data/reference/.

Run from the project root:
    venv/Scripts/python.exe scripts/run_kdd_verification.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import kdd_engine as kdd  # noqa: E402


OUTPUT_DIR = ROOT / "docs" / "verification"
REFERENCE_MODEL_FILES = [
    ROOT / "models" / "growth_classification" / "preprocessing_pipeline_reference.joblib",
    ROOT / "models" / "growth_classification" / "decision_tree_best.joblib",
    ROOT / "models" / "growth_classification" / "random_forest_best.joblib",
    ROOT / "models" / "growth_classification" / "model_config.json",
    ROOT / "models" / "association_rules" / "filtered_ranked_rules.csv",
]
REFERENCE_DATASETS = ["historical", "inflation", "private_sector_credit"]
VERIFIED_HASHES = {
    "historical_economic_growth_kdd_dataset.csv": "4195d673a487a166c554cdc31257cb408cf9a8d8bc0bf68db64763f44d5c384e",
    "world_bank_inflation_FP.CPI.TOTL.ZG.csv": "da40493a9c5c4a7c3c6cb123089906ae9e86486387dba9a3841207f8c2cf5780",
    "world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv": "1486b0f505dbf83b1f5e1f1b57c344792884354080bc5aff988dc40653bffaaf",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sqlite_table_counts(db_dir: Path) -> dict:
    counts = {}
    for filename in ["business_warehouse.db", "economic_analysis_mart.db"]:
        path = db_dir / filename
        if not path.exists():
            continue
        connection = sqlite3.connect(path)
        try:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            counts[filename] = {
                table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                for table in tables
            }
        finally:
            connection.close()
    return counts


def compare_classification(results: dict) -> list[dict]:
    reference = pd.read_csv(ROOT / "models" / "growth_classification" / "metrics_comparison.csv")
    checks = []
    for model_name in ["baseline_majority", "decision_tree", "random_forest"]:
        for split in ["validation", "test"]:
            ref_row = reference[(reference["model"] == model_name) & (reference["split"] == split)].iloc[0]
            actual = results["classification"]["metrics"][model_name][split]
            row = {
                "model": model_name,
                "split": split,
                "actual": {k: actual[k] for k in ["accuracy", "balanced_accuracy", "macro_f1"]},
                "reference": {k: float(ref_row[k]) for k in ["accuracy", "balanced_accuracy", "macro_f1"]},
                "confusion_matrix_actual": actual["confusion_matrix"]["matrix"],
                "confusion_matrix_reference": [
                    [int(ref_row["true_zero_pred_zero"]), int(ref_row["true_zero_pred_positive"])],
                    [int(ref_row["true_positive_pred_zero"]), int(ref_row["true_positive_pred_positive"])],
                ],
            }
            row["passed"] = all(
                abs(row["actual"][k] - row["reference"][k]) < 1e-10
                for k in ["accuracy", "balanced_accuracy", "macro_f1"]
            ) and row["confusion_matrix_actual"] == row["confusion_matrix_reference"]
            checks.append(row)
    return checks


def compare_association(results: dict) -> dict:
    reference = pd.read_csv(ROOT / "models" / "association_rules" / "filtered_ranked_rules.csv")
    actual = results["association"]["filtered_rules"]
    max_diffs = {
        column: float((actual[column].astype(float) - reference[column].astype(float)).abs().max())
        for column in ["support", "confidence", "lift"]
    }
    report = results["association"]["report"]
    return {
        "counts": report["counts"],
        "dataset": report["dataset"],
        "same_rule_order": actual["antecedents"].tolist() == reference["antecedents"].tolist()
        and actual["consequents"].tolist() == reference["consequents"].tolist(),
        "same_observation_counts": actual["n_observations"].astype(int).tolist()
        == reference["n_observations"].astype(int).tolist(),
        "max_abs_differences": max_diffs,
        "saved_reference_rules_loaded": report["verification"]["saved_reference_rules_loaded"],
        "passed": len(actual) == len(reference)
        and max(max_diffs.values()) < 1e-10
        and actual["antecedents"].tolist() == reference["antecedents"].tolist()
        and actual["consequents"].tolist() == reference["consequents"].tolist()
        and report["verification"]["executed_on_uploaded_data"] is True
        and report["verification"]["saved_reference_rules_loaded"] is False,
    }


def main() -> int:
    started = datetime.now(timezone.utc)
    model_hashes_before = {str(path.relative_to(ROOT)): sha256(path) for path in REFERENCE_MODEL_FILES}
    dataset_hashes_before = {
        path.name: sha256(path) for path in sorted((ROOT / "data" / "reference").glob("*.csv"))
    }
    reloaded = {
        "preprocessing_pipeline": joblib.load(ROOT / "models" / "growth_classification" / "preprocessing_pipeline_reference.joblib") is not None,
        "decision_tree": joblib.load(ROOT / "models" / "growth_classification" / "decision_tree_best.joblib") is not None,
        "random_forest": joblib.load(ROOT / "models" / "growth_classification" / "random_forest_best.joblib") is not None,
    }

    payloads = kdd.load_reference_payloads()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        execution_id = "development-verification-" + started.strftime("%Y%m%dT%H%M%SZ")
        with tempfile.TemporaryDirectory() as temp_root:
            temp_root = Path(temp_root)
            db_dir = temp_root / "db"
            artifact_dir = temp_root / "runs"
            results = kdd.run_kdd_pipeline(
                payloads,
                execution_id=execution_id,
                db_dir=db_dir,
                artifact_dir=artifact_dir,
            )
            classification_checks = compare_classification(results)
            association_check = compare_association(results)
            validation = results["databases"]["validation"]
            db_counts = sqlite_table_counts(db_dir)
            quality = results["preparation"]["quality"]
            integrated = results["integrated"]
            temp_artifact_path = Path(results["artifacts_dir"])

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            for filename in [
                "execution_summary.json",
                "historical_missing_values.csv",
                "historical_feature_outliers.csv",
                "classification_metrics.csv",
                "classification_test_predictions.csv",
                "association_filtered_rules.csv",
                "association_report.json",
            ]:
                shutil.copy2(temp_artifact_path / filename, OUTPUT_DIR / filename)

    model_hashes_after = {str(path.relative_to(ROOT)): sha256(path) for path in REFERENCE_MODEL_FILES}
    dataset_hashes_after = {
        path.name: sha256(path) for path in sorted((ROOT / "data" / "reference").glob("*.csv"))
    }
    references_unchanged = model_hashes_before == model_hashes_after and dataset_hashes_before == dataset_hashes_after
    hashes_match_documented = all(dataset_hashes_before.get(name) == digest for name, digest in VERIFIED_HASHES.items())

    pipeline_meta = results["pipeline_meta"]
    checks = {
        "saved_models_reloaded": all(reloaded.values()),
        "saved_models_reused_without_retraining": pipeline_meta["model_retrained"] is False
        and pipeline_meta["saved_model_reuse_only"] is True,
        "apriori_executed_on_uploaded_data": pipeline_meta["apriori_executed_on_uploaded_data"] is True
        and pipeline_meta["saved_reference_rules_loaded"] is False,
        "classification_reproduced": all(check["passed"] for check in classification_checks),
        "association_reproduced": association_check["passed"],
        "data_quality_reproduced": quality["raw_rows"] == 11250
        and quality["usable_rows"] == 11250
        and quality["outlier_summary"]["unique_rows_with_outliers"] == 2906
        and quality["outlier_summary"]["outlier_cells"] == 3454,
        "lag_cross_checks_passed": results["preparation"]["cross_checks"]["inflation"]["mismatched_values"] == 0
        and results["preparation"]["cross_checks"]["inflation"]["matching_values"] == 8779
        and results["preparation"]["cross_checks"]["private_sector_credit"]["mismatched_values"] == 0
        and results["preparation"]["cross_checks"]["private_sector_credit"]["matching_values"] == 7456,
        "integrated_rows": int(len(integrated)),
        "warehouse_fact_rows": validation["warehouse"]["fact_rows"],
        "mart_fact_rows": validation["mart"]["fact_rows"],
        "database_integrity": validation["warehouse"]["fact_rows"] == 14328
        and validation["mart"]["fact_rows"] == 14328
        and validation["warehouse"]["duplicate_fact_keys"] == 0
        and validation["warehouse"]["orphan_country_keys"] == 0
        and validation["warehouse"]["orphan_year_keys"] == 0
        and validation["mart"]["foreign_key_violations"] == 0
        and validation["mart"]["duplicate_fact_keys"] == 0,
        "interpretation_dynamic": results["interpretation"]["generated_from_execution_id"] == execution_id,
        "zero_python_warnings": len(caught_warnings) == 0,
        "reference_artifacts_unchanged": references_unchanged,
        "reference_hashes_match_documentation": hashes_match_documented,
    }
    all_passed = bool(
        checks["saved_models_reloaded"]
        and checks["saved_models_reused_without_retraining"]
        and checks["apriori_executed_on_uploaded_data"]
        and checks["classification_reproduced"]
        and checks["association_reproduced"]
        and checks["data_quality_reproduced"]
        and checks["lag_cross_checks_passed"]
        and checks["database_integrity"]
        and checks["interpretation_dynamic"]
        and checks["zero_python_warnings"]
        and checks["reference_artifacts_unchanged"]
        and checks["reference_hashes_match_documentation"]
    )

    summary = {
        "execution_id": execution_id,
        "generated_at_utc": started.isoformat(),
        "all_passed": all_passed,
        "checks": checks,
        "dataset_hashes": dataset_hashes_before,
        "saved_model_reload": reloaded,
        "classification_checks": classification_checks,
        "association_check": association_check,
        "database_validation": validation,
        "database_table_counts": db_counts,
        "preparation": {
            "missing_summary": quality.get("missing_table"),
            "outlier_summary": quality.get("outlier_summary"),
            "outcome_outlier_summary": quality.get("outcome_outlier_summary"),
            "cross_checks": results["preparation"]["cross_checks"],
            "treatment": quality.get("treatment"),
        },
        "transformation": results["transformation"]["integration_structure"],
        "interpretation": results["interpretation"],
        "pipeline_meta": pipeline_meta,
        "warnings": [str(w.message) for w in caught_warnings],
    }
    (OUTPUT_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    dt_test = results["classification"]["metrics"]["decision_tree"]["test"]
    dt_val = results["classification"]["metrics"]["decision_tree"]["validation"]
    report_lines = [
        "# Development-Time KDD Verification Report",
        "",
        f"- Execution ID: `{execution_id}`",
        f"- Generated (UTC): `{started.isoformat()}`",
        f"- Overall result: **{'PASSED' if all_passed else 'FAILED'}**",
        "",
        "This verification runs the upload-driven KDD engine in an isolated temporary SQLite/artifact directory on copies of the three official datasets in `data/reference/`. It does not populate the project warehouse/mart used by the dashboard, does not modify `models/` or `data/reference/`, and its outputs are stored only under `docs/verification/` for development verification.",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for name, value in checks.items():
        report_lines.append(f"| `{name}` | `{value}` |")
    report_lines += [
        "",
        "## Classification reproduction",
        "",
        f"- Decision Tree validation: accuracy {dt_val['accuracy']:.4f}, balanced accuracy {dt_val['balanced_accuracy']:.4f}, macro F1 {dt_val['macro_f1']:.4f}",
        f"- Decision Tree test: accuracy {dt_test['accuracy']:.4f}, balanced accuracy {dt_test['balanced_accuracy']:.4f}, macro F1 {dt_test['macro_f1']:.4f}",
        f"- Saved model retrained during execution: `{pipeline_meta['model_retrained']}`",
        f"- Saved model reuse only: `{pipeline_meta['saved_model_reuse_only']}`",
        "",
        "## Association rule generation",
        "",
        f"- Frequent itemsets generated: {association_check['counts']['frequent_itemsets']}",
        f"- Rules generated: {association_check['counts']['generated_rules']}",
        f"- Outcome-consequent rules: {association_check['counts']['outcome_consequent_rules']}",
        f"- Filtered ranked rules: {association_check['counts']['filtered_ranked_rules']}",
        f"- Apriori executed on uploaded data: `{checks['apriori_executed_on_uploaded_data']}`",
        f"- Saved reference rules loaded: `{association_check['saved_reference_rules_loaded']}`",
        f"- Maximum absolute difference vs reference rules (support/confidence/lift): `{association_check['max_abs_differences']}`",
        "",
        "## Data quality, integration, and databases",
        "",
        f"- Historical rows: {quality['raw_rows']} raw / {quality['usable_rows']} usable; countries: {quality['countries']}; years: {quality['year_min']}–{quality['year_max']}",
        f"- Historical feature outlier cells/rows: {quality['outlier_summary']['outlier_cells']} / {quality['outlier_summary']['unique_rows_with_outliers']}",
        f"- Lag cross-check matches: inflation {results['preparation']['cross_checks']['inflation']['matching_values']} observed pairs, 0 mismatches; private-sector credit {results['preparation']['cross_checks']['private_sector_credit']['matching_values']} observed pairs, 0 mismatches",
        f"- Integrated entity-year rows: {len(integrated)}",
        f"- Warehouse fact rows: {validation['warehouse']['fact_rows']}; Data Mart fact rows: {validation['mart']['fact_rows']}",
        f"- Integrity: duplicate fact keys {validation['warehouse']['duplicate_fact_keys']}, warehouse orphan country/year keys {validation['warehouse']['orphan_country_keys']}/{validation['warehouse']['orphan_year_keys']}, mart FK violations {validation['mart']['foreign_key_violations']}",
        "",
        "## Preserved verification outputs",
        "",
        "- `docs/verification/verification_summary.json`",
        "- `docs/verification/execution_summary.json`",
        "- `docs/verification/historical_missing_values.csv`",
        "- `docs/verification/historical_feature_outliers.csv`",
        "- `docs/verification/classification_metrics.csv`",
        "- `docs/verification/classification_test_predictions.csv`",
        "- `docs/verification/association_filtered_rules.csv`",
        "- `docs/verification/association_report.json`",
        "",
        "## Dynamic interpretation summary",
        "",
    ]
    report_lines += [f"- {item}" for item in results["interpretation"]["data_quality_findings"][:2]]
    report_lines += [f"- {item}" for item in results["interpretation"]["classification_findings"][:2]]
    report_lines += [f"- {item}" for item in results["interpretation"]["association_findings"][:2]]
    (OUTPUT_DIR / "verification_report.md").write_text("\n".join(report_lines) + "\n")

    print(json.dumps({"all_passed": all_passed, "checks": checks}, indent=2, default=str))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
