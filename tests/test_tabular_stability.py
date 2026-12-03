"""Check the supplementary audit's maturity, fixed-window and control contracts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabular_stability import full_history_stability, full_history_windows, stability_configurations


class TabularStabilityTests(unittest.TestCase):
    def setUp(self):
        self.meta = pd.DataFrame({
            "booking_date": pd.to_datetime(["2015-07-01", "2015-07-02", "2015-07-03",
                                            "2015-09-01", "2015-09-01", "2015-09-03",
                                            "2015-09-16", "2015-09-16"]),
            "outcome_date": pd.to_datetime(["2015-07-10", "2015-07-11", "2015-09-02",
                                            "2015-09-10", "2015-09-10", "2015-09-20",
                                            "2015-09-25", "2015-10-01"]),
        })
        self.y = pd.Series([0, 1, 0, 0, 1, 1, 0, 1])
        self.schedule = pd.DataFrame({"fold": [1, 2],
            "validation_booking_min": ["2015-09-01", "2015-09-16"],
            "validation_booking_max": ["2015-09-15", "2015-10-06"]})
        self.selected = {"imputation": "median", "scaling": "minmax", "encoding": "onehot",
                         "company": "category", "country": "unknown", "outlier": "none",
                         "selection": None}

    def test_all_rows_in_dated_window_and_cutoff_purge_are_retained(self):
        folds, audit = full_history_windows(self.meta, self.y, self.schedule)
        self.assertEqual(folds[0][1].tolist(), [0, 1])
        self.assertEqual(folds[0][2].tolist(), [3, 4, 5])
        self.assertEqual(folds[1][1].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(audit.outcome_purged_rows.tolist(), [1, 1])
        self.assertTrue((audit.training_outcome_max < audit.validation_booking_min).all())
        self.assertTrue((audit.training_booking_max < audit.validation_booking_min).all())

    def test_any_post_snapshot_row_is_rejected(self):
        for column in ("booking_date", "outcome_date"):
            bad = self.meta.copy()
            bad.loc[0, column] = pd.Timestamp("2016-01-01")
            with self.assertRaisesRegex(ValueError, "original outcome-mature training"):
                full_history_windows(bad, self.y, self.schedule)

    def test_overlap_and_post_training_schedule_are_rejected(self):
        bad = self.schedule.copy()
        bad.loc[1, "validation_booking_min"] = "2015-09-15"
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            full_history_windows(self.meta, self.y, bad)
        bad = self.schedule.copy()
        bad.loc[1, "validation_booking_max"] = "2016-01-01"
        with self.assertRaisesRegex(ValueError, "original training period"):
            full_history_windows(self.meta, self.y, bad)

    def test_controls_change_only_scaling_and_company_and_preserve_selected(self):
        controls = stability_configurations(self.selected)
        self.assertEqual(controls["selected"], self.selected)
        self.assertEqual({(c["scaling"], c["company"]) for c in controls.values()},
                         {(s, c) for s in ("none", "standard", "minmax")
                          for c in ("drop", "category")})
        for config in controls.values():
            self.assertEqual({k: v for k, v in config.items() if k not in {"scaling", "company"}},
                             {k: v for k, v in self.selected.items() if k not in {"scaling", "company"}})

    def test_unreviewed_configuration_and_misaligned_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "recorded frozen"):
            stability_configurations({**self.selected, "encoding": "target"})
        with self.assertRaisesRegex(ValueError, "identical unique"):
            full_history_windows(self.meta, self.y[::-1], self.schedule)

    def test_every_control_uses_identical_purged_rows_without_mutating_policy(self):
        records = []
        features = pd.DataFrame({"example": range(len(self.meta))}, index=self.meta.index)
        snapshot = self.selected.copy()

        def record_fit(config, Xtrain, ytrain, Xvalidation, yvalidation):
            self.assertTrue(Xtrain.index.equals(ytrain.index))
            self.assertTrue(Xvalidation.index.equals(yvalidation.index))
            records.append((Xtrain.index.tolist(), Xvalidation.index.tolist()))
            return {"f1": .5, "precision": .5, "recall": .5, "accuracy": .5,
                    "roc_auc": .5, "train_rows": len(Xtrain)}, None

        with patch("tabular_stability.evaluate_configuration", side_effect=record_fit):
            result = full_history_stability(features, self.y, self.meta,
                                            self.schedule, self.selected)
        self.assertEqual(len(records), 12)
        self.assertTrue(all(pair == ([0, 1], [3, 4, 5]) for pair in records[:6]))
        self.assertTrue(all(pair == ([0, 1, 2, 3, 4], [6, 7]) for pair in records[6:]))
        self.assertTrue(result["summary"].windows.eq(2).all())
        self.assertEqual(self.selected, snapshot)


if __name__ == "__main__":
    unittest.main()
