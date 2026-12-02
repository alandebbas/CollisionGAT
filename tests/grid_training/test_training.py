"""Threshold-policy regression tests."""

from __future__ import annotations

import math
import unittest

import numpy as np

from discrete_dstar_gat_raw5_largeworld_fix.training import (
    CALIBRATION_LOGIT_SAFETY_MARGIN,
    ModePredictions,
    _apply_logit_safety_margin,
    calibrate_thresholds,
)


def _mode(
    probabilities: list[float],
    labels: list[int],
) -> ModePredictions:
    count = len(probabilities)
    return ModePredictions(
        probabilities=np.asarray(probabilities, dtype=np.float64),
        labels=np.asarray(labels, dtype=np.float64),
        sizes=np.full(count, 50, dtype=np.int64),
        obstacle_counts=np.full(count, 1_000, dtype=np.int64),
        regimes=("large_count",) * count,
        cases=("synthetic",) * count,
        scenario_ids=np.arange(count, dtype=np.int64),
        loss=0.0,
    )


class ThresholdPolicyTests(unittest.TestCase):
    def test_logit_margin_divides_threshold_odds(self) -> None:
        anchor = 0.8
        shifted = _apply_logit_safety_margin(anchor)
        anchor_odds = anchor / (1.0 - anchor)
        shifted_odds = shifted / (1.0 - shifted)
        self.assertAlmostEqual(
            shifted_odds,
            anchor_odds / math.exp(CALIBRATION_LOGIT_SAFETY_MARGIN),
            places=12,
        )
        self.assertLess(shifted, anchor)

    def test_calibration_uses_zero_fn_anchors_then_fixed_margin(self) -> None:
        full = _mode([0.01, 0.02, 0.40, 0.90], [0, 0, 1, 1])
        agent = _mode([0.01, 0.02, 0.50, 0.80], [0, 0, 1, 1])
        obstacle = _mode([0.01, 0.02, 0.60, 0.85], [0, 0, 1, 1])
        thresholds, report = calibrate_thresholds(
            {
                "full": full,
                "agents_only": agent,
                "obstacles_only": obstacle,
            }
        )
        self.assertTrue(report["passed"])
        for mode in ("full", "agents_only", "obstacles_only"):
            mode_report = report["by_mode"][mode]
            self.assertEqual(mode_report["anchor_selection"]["fn"], 0)
            self.assertEqual(mode_report["fn"], 0)
            self.assertLess(
                thresholds[mode],
                mode_report["anchor_threshold"],
            )
            self.assertEqual(
                mode_report["logit_safety_margin"],
                CALIBRATION_LOGIT_SAFETY_MARGIN,
            )

    def test_calibration_rejects_missing_positive_support(self) -> None:
        full = _mode([0.01, 0.02], [0, 0])
        with self.assertRaisesRegex(ValueError, "no positive support"):
            calibrate_thresholds(
                {
                    "full": full,
                    "agents_only": full,
                    "obstacles_only": full,
                }
            )

    def test_calibration_rejects_cause_label_outside_full_label(self) -> None:
        full = _mode([0.10, 0.90], [0, 1])
        invalid_agent = _mode([0.90, 0.10], [1, 0])
        obstacle = _mode([0.10, 0.90], [0, 1])
        with self.assertRaisesRegex(ValueError, "must be subsets"):
            calibrate_thresholds(
                {
                    "full": full,
                    "agents_only": invalid_agent,
                    "obstacles_only": obstacle,
                }
            )


if __name__ == "__main__":
    unittest.main()
