import unittest

import pandas as pd

from src.association_rules import extract_negative_aspect_transactions


class ExtractNegativeAspectTransactionsTests(unittest.TestCase):
    def test_keeps_only_negative_mentions_from_module_3_output(self):
        # Format produit par le module 3 (aspects_sample.csv)
        aspect_df = pd.DataFrame({
            "review_idx": [0, 0, 1, 1, 2],
            "sentence": ["a", "b", "c", "d", "e"],
            "aspect": ["emballage", "prix", "gout", "prix", "gout"],
            "review_sentiment": ["negatif", "negatif", "positif", "positif", "negatif"],
        })

        basket = extract_negative_aspect_transactions(aspect_df)

        self.assertEqual(sorted(basket.index.tolist()), [0, 2])
        self.assertTrue(basket.loc[0, "emballage_neg"])
        self.assertTrue(basket.loc[0, "prix_neg"])
        self.assertFalse(basket.loc[0, "gout_neg"])
        self.assertTrue(basket.loc[2, "gout_neg"])

    def test_rejects_aspect_table_without_sentiment(self):
        aspect_df = pd.DataFrame({"review_idx": [0], "aspect": ["prix"]})
        with self.assertRaises(ValueError):
            extract_negative_aspect_transactions(aspect_df)


if __name__ == "__main__":
    unittest.main()
