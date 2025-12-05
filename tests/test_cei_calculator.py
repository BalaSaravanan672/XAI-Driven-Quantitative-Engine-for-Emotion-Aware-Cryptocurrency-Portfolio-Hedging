import unittest
import sys
import os
import pandas as pd

# --- Add src to path ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.layer_3_fusion.cei_calculator import calculate_cei, process_text_inputs, WEIGHTS

class TestCEICalculator(unittest.TestCase):

    def test_cei_calculation(self):
        """
        Tests the final weighted-sum calculation.
        """
        norm_sent = 0.8  # High positive sentiment
        norm_pol = 0.2   # Low polarity (few negs)
        norm_fear = 0.7  # High fear
        norm_greed = 0.1 # Low greed
        norm_vol = 0.5   # Neutral volume
        
        # Calculate the expected value based on Table II weights
        expected = (
            (norm_sent * WEIGHTS["text_sentiment"]) +
            (norm_pol * WEIGHTS["text_polarity"]) +
            (norm_fear * WEIGHTS["video_fear"]) +
            (norm_greed * WEIGHTS["video_greed"]) +
            (norm_vol * WEIGHTS["social_volume"])
        )
        expected_cei = expected * 100.0
        
        result_cei = calculate_cei(norm_sent, norm_pol, norm_fear, norm_greed, norm_vol)
        
        # Use assertAlmostEqual for floating-point comparisons
        self.assertAlmostEqual(result_cei, expected_cei, "CEI weighted sum is incorrect")

    def test_cei_all_neutral(self):
        """
        Tests if all-neutral inputs (0.5) result in a CEI of 50.
        """
        result_cei = calculate_cei(0.5, 0.5, 0.5, 0.5, 0.5)
        self.assertAlmostEqual(result_cei, 50.0, "All-neutral input should result in CEI 50")

    def test_text_polarity_ratio(self):
        """
        Tests the polarity ratio calculation.
        """
        # 3 negative, 2 positive
        sim_text_data = {'s_text': [-0.9, -0.8, -0.95, 0.2, 0.15]}
        sim_sentiment_df = pd.DataFrame(sim_text_data)
        
        # We don't care about sentiment or volume for this test
        _, norm_pol, _ = process_text_inputs(sim_sentiment_df, 10.0, 2.0)
        
        # Ratio = 3/2 = 1.5. Normalized: 1 / (1 + exp(-1.5 + 1)) = 0.622...
        self.assertAlmostEqual(norm_pol, 0.622459, "Polarity ratio calculation is incorrect")

if __name__ == '__main__':
    unittest.main()