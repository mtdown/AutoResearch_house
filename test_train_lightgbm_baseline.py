import unittest

import numpy as np

import train


class LightGbmBaselineContractTests(unittest.TestCase):
    def test_feature_group_selection_supports_auxiliary_groups(self):
        feature_names = [
            "AMT_INCOME_TOTAL",
            "APP_CREDIT_TO_INCOME_RATIO",
            "bureau__row_count",
            "previous_application__last3__AMT_APPLICATION__mean",
            "credit_card_balance__last12m__AMT_BALANCE__mean",
        ]

        selected = train.select_feature_indices(
            feature_names,
            enabled_groups=("application_domain", "previous_application", "credit_card_balance"),
        )

        self.assertEqual(selected.tolist(), [1, 3, 4])

    def test_feature_group_selection_can_exclude_groups_from_all(self):
        feature_names = [
            "AMT_INCOME_TOTAL",
            "APP_CREDIT_TO_INCOME_RATIO",
            "bureau__row_count",
            "previous_application__last3__AMT_APPLICATION__mean",
        ]

        selected = train.select_feature_indices(
            feature_names,
            enabled_groups=("all",),
            disabled_groups=("bureau",),
        )

        self.assertEqual(selected.tolist(), [0, 1, 3])

    def test_feature_group_summary_counts_overlapping_groups(self):
        feature_names = [
            "AMT_INCOME_TOTAL",
            "APP_CREDIT_TO_INCOME_RATIO",
            "bureau__AMT_CREDIT_SUM__missing_rate",
            "previous_application__last3__AMT_APPLICATION__mean",
        ]

        summary = train.summarize_feature_groups(feature_names)

        self.assertEqual(summary["application_raw"], 1)
        self.assertEqual(summary["application_domain"], 1)
        self.assertEqual(summary["bureau"], 1)
        self.assertEqual(summary["missing_rates"], 1)
        self.assertEqual(summary["previous_application"], 1)
        self.assertEqual(summary["recency"], 1)

    def test_scale_pos_weight_matches_negative_positive_ratio(self):
        y = np.array([0, 0, 0, 1], dtype=np.float32)

        self.assertEqual(train.compute_scale_pos_weight(y), 3.0)


if __name__ == "__main__":
    unittest.main()
