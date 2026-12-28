"""Automated verification for the upload-driven KDD dashboard workflow.

Run from the project root with:
    venv/Scripts/python.exe -m unittest discover -s tests -v

The tests use isolated temporary database and execution-artifact directories.
They read the official files under data/reference/ and the saved reference
models/artifacts under models/, but never modify those reference files.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import kdd_engine as kdd  # noqa: E402


REFERENCE_ARTIFACT_FILES = [
    ROOT / "models" / "growth_classification" / "preprocessing_pipeline_reference.joblib",
    ROOT / "models" / "growth_classification" / "decision_tree_best.joblib",
    ROOT / "models" / "growth_classification" / "random_forest_best.joblib",
    ROOT / "models" / "growth_classification" / "model_config.json",
    ROOT / "models" / "growth_classification" / "evaluation_results.json",
    ROOT / "models" / "association_rules" / "filtered_ranked_rules.csv",
    ROOT / "models" / "association_rules" / "association_rules_report.json",
]

OFFICIAL_DOCUMENTED_HASHES = {
    "historical_economic_growth_kdd_dataset.csv": "4195d673a487a166c554cdc31257cb408cf9a8d8bc0bf68db64763f44d5c384e",
    "world_bank_inflation_FP.CPI.TOTL.ZG.csv": "da40493a9c5c4a7c3c6cb123089906ae9e86486387dba9a3841207f8c2cf5780",
    "world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv": "1486b0f505dbf83b1f5e1f1b57c344792884354080bc5aff988dc40653bffaaf",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_payloads():
    return kdd.load_reference_payloads()


def as_ui_files(payloads, rename=False):
    names = ["renamed_growth_panel.csv", "renamed_price_series.csv", "renamed_credit_series.csv"]
    result = []
    for index, (name, content) in enumerate(payloads):
        upload_name = names[index] if rename else name
        result.append((upload_name, content, "text/csv"))
    return result


def db_row_total(db_dir: Path) -> int:
    total = 0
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
            for table in tables:
                total += int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        finally:
            connection.close()
    return total


def db_table_counts(db_dir: Path) -> dict:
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


def make_constant_inflation_payload(payloads):
    historical_name, historical_bytes = payloads[0]
    frame = pd.read_csv(io.BytesIO(historical_bytes))
    observed_mask = frame["inflation_lag1_pct"].notna()
    frame.loc[observed_mask, "inflation_lag1_pct"] = 2.5
    return [
        (historical_name, frame.to_csv(index=False).encode("utf-8")),
        payloads[1],
        payloads[2],
    ]


class EngineAndReferenceTests(unittest.TestCase):
    def test_reference_hashes_are_documented_and_models_reload(self):
        files = kdd.reference_files()
        for role, filename in [
            ("historical", "historical_economic_growth_kdd_dataset.csv"),
            ("inflation", "world_bank_inflation_FP.CPI.TOTL.ZG.csv"),
            ("private_sector_credit", "world_bank_private_sector_credit_FS.AST.PRVT.GD.ZS.csv"),
        ]:
            self.assertEqual(sha256(files[role]), OFFICIAL_DOCUMENTED_HASHES[filename])
        import joblib

        pipeline = joblib.load(ROOT / "models" / "growth_classification" / "preprocessing_pipeline_reference.joblib")
        decision_tree = joblib.load(ROOT / "models" / "growth_classification" / "decision_tree_best.joblib")
        random_forest = joblib.load(ROOT / "models" / "growth_classification" / "random_forest_best.joblib")
        config = json.loads((ROOT / "models" / "growth_classification" / "model_config.json").read_text())
        self.assertEqual(list(config["raw_feature_columns"]), kdd.RAW_FEATURES)
        self.assertEqual(len(pipeline.named_steps["imputer"].get_feature_names_out()), 16)
        self.assertEqual(list(decision_tree.feature_names_in_), list(config["feature_names"]))
        self.assertEqual(list(random_forest.feature_names_in_), list(config["feature_names"]))

    def test_validation_rejects_bad_and_partial_sets_and_accepts_renamed_content(self):
        payloads = official_payloads()
        one = kdd.validate_uploads([payloads[0]])
        self.assertFalse(one["all_valid"])
        self.assertEqual(one["file_count"], 1)
        self.assertFalse(one["all_roles_present"])
        two = kdd.validate_uploads(payloads[:2])
        self.assertFalse(two["all_valid"])
        self.assertEqual(two["file_count"], 2)
        self.assertFalse(two["all_roles_present"])

        renamed = [
            ("anything_one.csv", payloads[0][1]),
            ("anything_two.csv", payloads[1][1]),
            ("anything_three.csv", payloads[2][1]),
        ]
        renamed_validation = kdd.validate_uploads(renamed)
        self.assertTrue(renamed_validation["all_valid"], renamed_validation["errors"])
        self.assertEqual(renamed_validation["roles"]["historical"]["file"]["name"], "anything_one.csv")
        self.assertEqual(renamed_validation["roles"]["inflation"]["file"]["name"], "anything_two.csv")
        self.assertEqual(renamed_validation["roles"]["private_sector_credit"]["file"]["name"], "anything_three.csv")

        gdp_path = ROOT / "data" / "raw" / "ml_training" / "wb_official" / "gdp_growth" / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_10984.csv"
        if gdp_path.exists():
            wrong = kdd.validate_uploads([
                payloads[0],
                ("gdp_growth.csv", gdp_path.read_bytes()),
                payloads[2],
            ])
            self.assertFalse(wrong["all_valid"])
            combined_errors = " ".join(wrong["errors"])
            self.assertIn("GDP Growth", combined_errors)
            self.assertIn("already incorporated", combined_errors)

        corrupt = kdd.validate_uploads([
            payloads[0],
            payloads[1],
            ("not_a_dataset.csv", b"this is not a valid dataset\n1,2,3\n"),
        ])
        self.assertFalse(corrupt["all_valid"])
        self.assertTrue(any("not_a_dataset.csv" in error for error in corrupt["errors"]))

        duplicate = kdd.validate_uploads([payloads[0], payloads[1], payloads[1]])
        self.assertFalse(duplicate["all_valid"])
        self.assertTrue(duplicate["errors"])

        extra = kdd.validate_uploads(list(payloads) + [("extra.csv", b"a,b\n1,2\n")])
        self.assertFalse(extra["all_valid"])
        self.assertTrue(any("Uploaded 4 files" in error for error in extra["errors"]))

    def test_engine_reproduces_verified_results_and_persists_isolated_artifacts(self):
        before_hashes = {str(path): sha256(path) for path in REFERENCE_ARTIFACT_FILES}
        before_reference_hashes = {name: sha256(ROOT / "data" / "reference" / name) for name in OFFICIAL_DOCUMENTED_HASHES}
        payloads = official_payloads()
        renamed_payloads = [
            ("renamed_growth_panel.csv", payloads[0][1]),
            ("renamed_price_series.csv", payloads[1][1]),
            ("renamed_credit_series.csv", payloads[2][1]),
        ]
        with tempfile.TemporaryDirectory() as temp_root:
            temp_root = Path(temp_root)
            db_dir = temp_root / "db"
            artifact_dir = temp_root / "runs"
            results = kdd.run_kdd_pipeline(
                renamed_payloads,
                execution_id="automated-verification-run",
                db_dir=db_dir,
                artifact_dir=artifact_dir,
            )

            # Selection/preprocessing.
            quality = results["preparation"]["quality"]
            self.assertEqual(quality["raw_rows"], 11250)
            self.assertEqual(quality["usable_rows"], 11250)
            self.assertEqual(quality["unusable_rows"], 0)
            self.assertEqual(quality["duplicate_country_year_rows_detected"], 0)
            self.assertEqual(quality["countries"], 214)
            self.assertEqual((quality["year_min"], quality["year_max"]), (1961, 2025))
            self.assertEqual(quality["target_counts"], {"Positive Growth": 9279, "Zero/Negative Growth": 1971})
            self.assertEqual(quality["split_counts"], {"train": 7307, "validation": 2085, "test": 1858})
            self.assertEqual(quality["outlier_summary"]["unique_rows_with_outliers"], 2906)
            self.assertEqual(quality["outlier_summary"]["outlier_cells"], 3454)
            self.assertEqual(results["preparation"]["cross_checks"]["inflation"]["matching_values"], 8779)
            self.assertEqual(results["preparation"]["cross_checks"]["inflation"]["mismatched_values"], 0)
            self.assertEqual(results["preparation"]["cross_checks"]["private_sector_credit"]["matching_values"], 7456)
            self.assertEqual(results["preparation"]["cross_checks"]["private_sector_credit"]["mismatched_values"], 0)

            # Transformation and integration.
            integrated = results["integrated"]
            self.assertEqual(len(integrated), 14328)
            self.assertEqual(int(integrated["Year"].min()), 1960)
            self.assertEqual(int(integrated["Year"].max()), 2025)
            self.assertFalse(integrated.duplicated(["Country Code", "Year"]).any())

            # Classification: saved models reused, reproducible metrics.
            classification = results["classification"]
            self.assertIs(classification["info"]["model_retrained"], False)
            self.assertIs(classification["info"]["saved_model_reuse_only"], True)
            self.assertEqual(classification["info"]["raw_feature_columns"], kdd.RAW_FEATURES)
            reference_metrics = pd.read_csv(ROOT / "models" / "growth_classification" / "metrics_comparison.csv")
            for model_name in ["baseline_majority", "decision_tree", "random_forest"]:
                for split in ["validation", "test"]:
                    ref_row = reference_metrics[(reference_metrics["model"] == model_name) & (reference_metrics["split"] == split)].iloc[0]
                    actual = classification["metrics"][model_name][split]
                    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]:
                        self.assertAlmostEqual(actual[metric], float(ref_row[metric]), places=10, msg=f"{model_name} {split} {metric}")
                    self.assertEqual(actual["confusion_matrix"]["matrix"], [
                        [int(ref_row["true_zero_pred_zero"]), int(ref_row["true_zero_pred_positive"])],
                        [int(ref_row["true_positive_pred_zero"]), int(ref_row["true_positive_pred_positive"])],
                    ])

            # Association mining: fresh Apriori execution and exact rule reproduction.
            association = results["association"]
            report = association["report"]
            self.assertIs(report["verification"]["executed_on_uploaded_data"], True)
            self.assertIs(report["verification"]["saved_reference_rules_loaded"], False)
            self.assertEqual(report["counts"]["frequent_itemsets"], 998)
            self.assertEqual(report["counts"]["generated_rules"], 2970)
            self.assertEqual(report["counts"]["outcome_consequent_rules"], 428)
            self.assertEqual(report["counts"]["filtered_ranked_rules"], 227)
            self.assertEqual(report["dataset"]["analysis_rows"], 4037)
            self.assertEqual(report["dataset"]["analysis_countries"], 165)
            self.assertEqual(
                {key: int(value["count"]) for key, value in report["counts"]["by_outcome"].items()},
                {
                    "GDP_Growth_Outcome=Negative/Zero": 3,
                    "GDP_Growth_Outcome=Low Positive": 101,
                    "GDP_Growth_Outcome=High Positive": 123,
                },
            )
            reference_rules = pd.read_csv(ROOT / "models" / "association_rules" / "filtered_ranked_rules.csv")
            actual_rules = association["filtered_rules"]
            self.assertEqual(len(actual_rules), len(reference_rules))
            self.assertEqual(actual_rules["antecedents"].tolist(), reference_rules["antecedents"].tolist())
            self.assertEqual(actual_rules["consequents"].tolist(), reference_rules["consequents"].tolist())
            for column in ["support", "confidence", "lift"]:
                self.assertTrue((actual_rules[column].astype(float) - reference_rules[column].astype(float)).abs().max() < 1e-10)
            self.assertEqual(actual_rules["n_observations"].astype(int).tolist(), reference_rules["n_observations"].astype(int).tolist())

            # Warehouse and data mart from the current execution.
            self.assertEqual(results["databases"]["validation"]["warehouse"]["fact_rows"], 14328)
            self.assertEqual(results["databases"]["validation"]["mart"]["fact_rows"], 14328)
            self.assertEqual(results["databases"]["validation"]["warehouse"]["duplicate_fact_keys"], 0)
            self.assertEqual(results["databases"]["validation"]["warehouse"]["orphan_country_keys"], 0)
            self.assertEqual(results["databases"]["validation"]["warehouse"]["orphan_year_keys"], 0)
            self.assertEqual(results["databases"]["validation"]["mart"]["foreign_key_violations"], 0)
            self.assertEqual(results["databases"]["validation"]["mart"]["duplicate_fact_keys"], 0)
            counts = db_table_counts(db_dir)
            self.assertEqual(counts["business_warehouse.db"]["fact_economic_indicators"], 14328)
            self.assertEqual(counts["economic_analysis_mart.db"]["Fact_Economic_Indicators"], 14328)

            # Dynamic interpretation and persisted isolated artifacts.
            self.assertEqual(results["interpretation"]["generated_from_execution_id"], "automated-verification-run")
            self.assertTrue(any("11,250" in finding for finding in results["interpretation"]["data_quality_findings"]))
            self.assertTrue(any("0.7164" in finding or "0.5679" in finding for finding in results["interpretation"]["classification_findings"]))
            self.assertTrue(any("227" in finding for finding in results["interpretation"]["association_findings"]))
            artifact_path = Path(results["artifacts_dir"])
            self.assertEqual(artifact_path, artifact_dir / "automated-verification-run")
            for expected_file in [
                "execution_summary.json",
                "historical_missing_values.csv",
                "historical_feature_outliers.csv",
                "classification_metrics.csv",
                "classification_test_predictions.csv",
                "association_filtered_rules.csv",
                "association_report.json",
                "cleaned_historical_dataset.csv",
                "integrated_economic_dataset.csv",
            ]:
                self.assertTrue((artifact_path / expected_file).exists(), expected_file)
            summary = json.loads((artifact_path / "execution_summary.json").read_text())
            self.assertEqual(summary["execution_id"], "automated-verification-run")
            self.assertEqual(summary["pipeline_meta"]["model_retrained"], False)

        after_hashes = {str(path): sha256(path) for path in REFERENCE_ARTIFACT_FILES}
        self.assertEqual(before_hashes, after_hashes)
        after_reference_hashes = {name: sha256(ROOT / "data" / "reference" / name) for name in OFFICIAL_DOCUMENTED_HASHES}
        self.assertEqual(before_reference_hashes, after_reference_hashes)

    def test_degenerate_valid_file_fails_without_partial_results_or_database_records(self):
        payloads = make_constant_inflation_payload(official_payloads())
        validation = kdd.validate_uploads(payloads)
        self.assertTrue(validation["all_valid"], validation["errors"])
        with tempfile.TemporaryDirectory() as temp_root:
            temp_root = Path(temp_root)
            db_dir = temp_root / "db"
            artifact_dir = temp_root / "runs"
            with self.assertRaises(ValueError) as context:
                kdd.run_kdd_pipeline(payloads, execution_id="must-fail", db_dir=db_dir, artifact_dir=artifact_dir)
            self.assertIn("Empty discretization category for Inflation", str(context.exception))
            self.assertEqual(db_row_total(db_dir), 0)
            self.assertFalse((artifact_dir / "must-fail").exists())


class DashboardEndToEndTests(unittest.TestCase):
    def _set_temp_env(self, temp_root: Path):
        self._old_db_env = os.environ.get("KDD_DATABASE_DIR")
        self._old_runs_env = os.environ.get("KDD_EXECUTION_RUNS_DIR")
        self.db_dir = temp_root / "db"
        self.runs_dir = temp_root / "runs"
        os.environ["KDD_DATABASE_DIR"] = str(self.db_dir)
        os.environ["KDD_EXECUTION_RUNS_DIR"] = str(self.runs_dir)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)

    def _restore_env(self):
        for key, old in [("KDD_DATABASE_DIR", self._old_db_env), ("KDD_EXECUTION_RUNS_DIR", self._old_runs_env)]:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

    def test_dashboard_starts_empty_and_gates_uploads_and_validation(self):
        payloads = official_payloads()
        with tempfile.TemporaryDirectory() as temp_root:
            self._set_temp_env(Path(temp_root))
            try:
                self.app.run()
                self.assertEqual(len(self.app.exception), 0)
                self.assertEqual(self.app.session_state["kdd_status"], "Waiting for uploads")
                self.assertIsNone(self.app.session_state["kdd_results"])
                process_button = self.app.button(key="kdd_process_button")
                self.assertTrue(process_button.disabled)
                self.assertEqual(len(self.app.metric), 0)
                for page in [
                    "Data Preparation",
                    "Uploaded Data KDD",
                    "Warehouse & Data Mart",
                    "Classification",
                    "Association Rules",
                    "Interpretation & Evaluation",
                ]:
                    self.app.sidebar.radio[0].set_value(page).run()
                    self.assertEqual(len(self.app.exception), 0, page)
                    self.assertTrue(
                        any("No analytical results available yet" in m.value for m in self.app.markdown),
                        page,
                    )
                    self.assertEqual(len(self.app.metric), 0, page)
                self.assertEqual(db_row_total(self.db_dir), 0)

                self.app.sidebar.radio[0].set_value("Executive Overview").run()
                self.app.file_uploader[0].set_value(as_ui_files(payloads[:1])).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Waiting for uploads")
                self.assertTrue(self.app.button(key="kdd_process_button").disabled)
                self.assertIsNone(self.app.session_state["kdd_results"])

                self.app.file_uploader[0].set_value(as_ui_files(payloads[:2])).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Waiting for uploads")
                self.assertTrue(self.app.button(key="kdd_process_button").disabled)
                self.assertIsNone(self.app.session_state["kdd_results"])

                gdp_path = ROOT / "data" / "raw" / "ml_training" / "wb_official" / "gdp_growth" / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_10984.csv"
                if gdp_path.exists():
                    wrong_files = [
                        (payloads[0][0], payloads[0][1], "text/csv"),
                        ("gdp_growth.csv", gdp_path.read_bytes(), "text/csv"),
                        (payloads[2][0], payloads[2][1], "text/csv"),
                    ]
                    self.app.file_uploader[0].set_value(wrong_files).run()
                    self.assertEqual(self.app.session_state["kdd_status"], "Failed")
                    self.assertFalse(self.app.session_state["kdd_validation"]["all_valid"])
                    self.assertTrue(self.app.button(key="kdd_process_button").disabled)
                    self.assertIsNone(self.app.session_state["kdd_results"])
                    self.assertTrue(any("GDP Growth" in e or "already incorporated" in e for e in self.app.session_state["kdd_validation"]["errors"]))

                corrupt_files = [
                    (payloads[0][0], payloads[0][1], "text/csv"),
                    (payloads[1][0], payloads[1][1], "text/csv"),
                    ("broken.csv", b"not a dataset\n1,2\n", "text/csv"),
                ]
                self.app.file_uploader[0].set_value(corrupt_files).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Failed")
                self.assertFalse(self.app.session_state["kdd_validation"]["all_valid"])
                self.assertTrue(self.app.button(key="kdd_process_button").disabled)
                self.assertIsNone(self.app.session_state["kdd_results"])

                renamed_files = as_ui_files(payloads, rename=True)
                self.app.file_uploader[0].set_value(renamed_files).run()
                validation = self.app.session_state["kdd_validation"]
                self.assertTrue(validation["all_valid"], validation["errors"])
                self.assertEqual(self.app.session_state["kdd_status"], "Ready to process")
                self.assertFalse(self.app.button(key="kdd_process_button").disabled)
                self.assertIsNone(self.app.session_state["kdd_results"])
                self.assertEqual(len(self.app.metric), 0)
                self.assertEqual(db_row_total(self.db_dir), 0)
            finally:
                self._restore_env()

    def test_dashboard_success_replacement_and_failure_clear_stale_state(self):
        payloads = official_payloads()
        with tempfile.TemporaryDirectory() as temp_root:
            self._set_temp_env(Path(temp_root))
            try:
                self.app.run()
                self.app.file_uploader[0].set_value(as_ui_files(payloads)).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Ready to process")
                self.app.button(key="kdd_process_button").click().run()
                self.assertEqual(len(self.app.exception), 0)
                self.assertEqual(self.app.session_state["kdd_status"], "Completed")
                results = self.app.session_state["kdd_results"]
                self.assertIsNotNone(results)
                self.assertIs(results["pipeline_meta"]["model_retrained"], False)
                self.assertIs(results["pipeline_meta"]["saved_model_reuse_only"], True)
                self.assertIs(results["pipeline_meta"]["apriori_executed_on_uploaded_data"], True)
                self.assertIs(results["pipeline_meta"]["saved_reference_rules_loaded"], False)
                self.assertEqual(len(results["validation"]["content_manifest"]), 3)
                counts = db_table_counts(self.db_dir)
                self.assertEqual(counts["business_warehouse.db"]["fact_economic_indicators"], 14328)
                self.assertEqual(counts["economic_analysis_mart.db"]["Fact_Economic_Indicators"], 14328)

                # All result pages render from current execution with no exceptions.
                for page in [
                    "Data Preparation",
                    "Uploaded Data KDD",
                    "Warehouse & Data Mart",
                    "Classification",
                    "Association Rules",
                    "Interpretation & Evaluation",
                ]:
                    self.app.sidebar.radio[0].set_value(page).run()
                    self.assertEqual(len(self.app.exception), 0, page)
                    self.assertFalse(
                        any("No analytical results available yet" in m.value for m in self.app.markdown),
                        page,
                    )

                # Replace one file: content signature changes -> previous results invalidated.
                self.app.sidebar.radio[0].set_value("Executive Overview").run()
                modified = [
                    (payloads[0][0], payloads[0][1] + b"\n"),
                    payloads[1],
                    payloads[2],
                ]
                self.app.file_uploader[0].set_value(as_ui_files(modified)).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Ready to process")
                self.assertIsNone(self.app.session_state["kdd_results"])
                self.assertEqual(db_row_total(self.db_dir), 0)
                self.assertEqual(len(self.app.metric), 0)

                # Structurally valid but degenerate file passes validation, fails during Apriori,
                # and cannot expose stale results or populated database rows.
                degenerate = make_constant_inflation_payload(payloads)
                self.app.file_uploader[0].set_value(as_ui_files(degenerate)).run()
                self.assertEqual(self.app.session_state["kdd_status"], "Ready to process")
                self.assertTrue(self.app.session_state["kdd_validation"]["all_valid"])
                self.app.button(key="kdd_process_button").click().run()
                self.assertEqual(self.app.session_state["kdd_status"], "Failed")
                self.assertIsNone(self.app.session_state["kdd_results"])
                self.assertIn("Empty discretization category for Inflation", self.app.session_state["kdd_error"])
                self.assertEqual(db_row_total(self.db_dir), 0)
                for page in ["Data Preparation", "Warehouse & Data Mart", "Classification", "Association Rules", "Interpretation & Evaluation"]:
                    self.app.sidebar.radio[0].set_value(page).run()
                    self.assertEqual(len(self.app.exception), 0, page)
                    self.assertTrue(any("No analytical results available yet" in m.value for m in self.app.markdown), page)
                    self.assertEqual(len(self.app.metric), 0, page)
            finally:
                self._restore_env()


if __name__ == "__main__":
    unittest.main(verbosity=2)
