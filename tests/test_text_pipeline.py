import unittest
import sys
import os
import pandas as pd

# --- Add src to path ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.layer_2_analysis.text_pipeline import process_text_pipeline

class TestTextPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """
        This loads the model once for all tests in this class.
        It's slow, which is why this is an integration test.
        """
        print("\nLoading RoBERTa model for testing (this may take a moment)...")
        cls.test_tweets = [
            "BTC is going to the moon!",
            "I am selling all my crypto, this is a scam."
        ]
        cls.results = process_text_pipeline(cls.test_tweets)

    def test_pipeline_runs(self):
        """
        Tests that the pipeline runs and returns a DataFrame.
        """
        self.assertIsInstance(self.results, pd.DataFrame, "Pipeline did not return a DataFrame")
        self.assertEqual(len(self.results), 2, "Pipeline did not process all tweets")

    def test_s_text_calculation(self):
        """
        Tests that S_text (P_pos - P_neg) is calculated correctly.
        """
        for _, row in self.results.iterrows():
            s_text = row['s_text']
            p_pos_neg = row['p_pos'] - row['p_neg']
            self.assertAlmostEqual(s_text, p_pos_neg, "S_text score is not P_pos - P_neg")

if __name__ == '__main__':
    unittest.main()