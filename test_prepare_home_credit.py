import csv
import math
import shutil
import uuid
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import prepare


class HomeCreditPrepareTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / f".test_home_credit_{uuid.uuid4().hex}"
        self.root.mkdir()
        self.data_dir = self.root / "input" / "home-credit-default-risk"
        self.data_dir.mkdir(parents=True)

        train = pd.DataFrame(
            {
                "SK_ID_CURR": [100001, 100002, 100003, 100004, 100005, 100006],
                "TARGET": [0, 1, 0, 1, 0, 1],
                "AMT_INCOME_TOTAL": [100000, 200000, np.nan, 120000, 180000, 160000],
                "DAYS_BIRTH": [-12000, -15000, -10000, -20000, -14000, -17000],
                "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans", "Cash loans", None, "Cash loans", "Revolving loans"],
            }
        )
        test = pd.DataFrame(
            {
                "SK_ID_CURR": [200001, 200002],
                "AMT_INCOME_TOTAL": [130000, np.nan],
                "DAYS_BIRTH": [-12500, -15500],
                "NAME_CONTRACT_TYPE": ["Cash loans", "Unknown type"],
            }
        )
        train.to_csv(self.data_dir / "application_train.csv", index=False)
        test.to_csv(self.data_dir / "application_test.csv", index=False)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_prepare_builds_fixed_arrays_and_submission_template(self):
        artifact_dir = prepare.prepare_data(input_dir=self.data_dir, cache_dir=self.root / "cache")
        arrays = prepare.load_prepared_data(artifact_dir)

        self.assertEqual(arrays.x_train.shape[1], arrays.x_val.shape[1])
        self.assertEqual(arrays.x_train.shape[1], arrays.x_test.shape[1])
        self.assertEqual(arrays.y_train.dtype, np.float32)
        self.assertEqual(arrays.test_ids.tolist(), [200001, 200002])
        self.assertTrue(np.isfinite(arrays.x_train).all())
        self.assertTrue(np.isfinite(arrays.x_val).all())
        self.assertTrue(np.isfinite(arrays.x_test).all())
        self.assertGreater(arrays.x_train.shape[0], 0)
        self.assertGreater(arrays.x_val.shape[0], 0)

        submission_path = artifact_dir / "submission_template.csv"
        with submission_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["SK_ID_CURR"], "200001")
        self.assertEqual(rows[0]["TARGET"], "0.0")

    def test_prepare_uses_common_auxiliary_table_aggregations_when_available(self):
        bureau = pd.DataFrame(
            {
                "SK_ID_CURR": [100001, 100001, 100002, 200001],
                "SK_ID_BUREAU": [1, 2, 3, 4],
                "DAYS_CREDIT": [-10, -300, -20, -50],
                "AMT_CREDIT_SUM": [1000.0, 2000.0, 3000.0, 4000.0],
                "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Closed"],
            }
        )
        previous = pd.DataFrame(
            {
                "SK_ID_CURR": [100001, 100002, 100002, 200001],
                "SK_ID_PREV": [10, 20, 21, 30],
                "DAYS_DECISION": [-5, -40, -400, -2],
                "AMT_APPLICATION": [500.0, 600.0, 700.0, 800.0],
                "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved", "Approved"],
            }
        )
        bureau.to_csv(self.data_dir / "bureau.csv", index=False)
        previous.to_csv(self.data_dir / "previous_application.csv", index=False)

        artifact_dir = prepare.prepare_data(input_dir=self.data_dir, cache_dir=self.root / "cache")
        arrays = prepare.load_prepared_data(artifact_dir)

        joined_names = "\n".join(arrays.feature_names)
        self.assertIn("bureau__row_count", joined_names)
        self.assertIn("previous_application__row_count", joined_names)
        self.assertIn("previous_application__last1__AMT_APPLICATION__mean", joined_names)
        self.assertGreater(arrays.x_train.shape[1], 6)

    def test_metric_matches_pairwise_auc(self):
        y_true = np.array([0, 0, 1, 1], dtype=np.float32)
        y_score = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float32)

        self.assertTrue(math.isclose(prepare.evaluate_auc(y_true, y_score), 0.75))

    def test_metric_rejects_single_class_validation(self):
        y_true = np.array([1, 1, 1], dtype=np.float32)
        y_score = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        with self.assertRaises(ValueError):
            prepare.evaluate_auc(y_true, y_score)


if __name__ == "__main__":
    unittest.main()
