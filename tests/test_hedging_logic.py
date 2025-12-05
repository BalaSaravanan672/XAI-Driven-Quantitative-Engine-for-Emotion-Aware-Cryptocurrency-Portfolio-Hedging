import unittest
import sys
import os

# --- Add src to path ---
# This allows the test to find our 'src' module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.layer_5_hedging.hedging_logic import get_target_hedge_ratio

class TestHedgingLogic(unittest.TestCase):

    def test_rule_1_extreme_fear(self):
        """
        Tests: If CEI < 20 (Extreme Fear) ^ V_pred > 5% then H_target = 0.8
        """
        cei = 15.0
        vol = 0.06 # (6%)
        ratio = get_target_hedge_ratio(cei, vol)
        self.assertEqual(ratio, 0.8, "Failed Rule 1: Extreme Fear")

    def test_rule_2_extreme_greed(self):
        """
        Tests: If CEI > 80 (Extreme Greed) ^ V_pred > 5%, then H_target = 0.6
        """
        cei = 85.0
        vol = 0.07 # (7%)
        ratio = get_target_hedge_ratio(cei, vol)
        self.assertEqual(ratio, 0.6, "Failed Rule 2: Extreme Greed")

    def test_rule_3_neutral_low_vol(self):
        """
        Tests: If 40 < CEI < 60 (Neutral) ^ V_pred < 2%, then H_target = 0.1
        """
        cei = 50.0
        vol = 0.015 # (1.5%)
        ratio = get_target_hedge_ratio(cei, vol)
        self.assertEqual(ratio, 0.1, "Failed Rule 3: Neutral Low-Vol")

    def test_default_high_vol(self):
        """
        Tests the default case for high volatility
        """
        cei = 30.0 # Not in a rule
        vol = 0.06 # (6%)
        ratio = get_target_hedge_ratio(cei, vol)
        self.assertEqual(ratio, 0.5, "Failed Default High-Vol")

    def test_default_low_vol(self):
        """
        Tests the default case for low volatility
        """
        cei = 70.0 # Not in a rule
        vol = 0.01 # (1%)
        ratio = get_target_hedge_ratio(cei, vol)
        self.assertEqual(ratio, 0.0, "Failed Default Low-Vol")

if __name__ == '__main__':
    unittest.main()