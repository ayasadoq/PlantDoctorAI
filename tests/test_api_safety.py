import unittest

import numpy as np

import api


class PredictionSafetyTests(unittest.TestCase):
    def test_low_score_is_uncertain(self):
        probabilities = np.array([0.79, 0.21])
        self.assertTrue(api.is_uncertain_prediction(probabilities, 0))

    def test_close_scores_are_uncertain(self):
        probabilities = np.array([0.55, 0.45])
        api.CONFIDENCE_THRESHOLD = 0.50
        self.assertTrue(api.is_uncertain_prediction(probabilities, 0))

    def test_separated_score_is_not_uncertain(self):
        probabilities = np.array([0.95, 0.04, 0.01])
        api.CONFIDENCE_THRESHOLD = 0.80
        self.assertFalse(api.is_uncertain_prediction(probabilities, 0))

    def test_invalid_threshold_is_rejected(self):
        api.CONFIDENCE_THRESHOLD = 1.20
        with self.assertRaisesRegex(RuntimeError, "between 0 and 1"):
            api.is_uncertain_prediction(np.array([0.6, 0.4]), 0)
        api.CONFIDENCE_THRESHOLD = 0.80


if __name__ == "__main__":
    unittest.main()
