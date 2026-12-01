import unittest

from sports_edge.market import compare_model_to_market, summarize_book_quotes, two_way_market


class TwoWayMarketTests(unittest.TestCase):
    def test_removes_two_way_vig(self):
        result = two_way_market(
            [{"name": "Home", "price": 1.91}, {"name": "Away", "price": 1.91}],
            "Home", "Away",
        )
        self.assertAlmostEqual(result["no_vig_first_probability"], 0.5)
        self.assertAlmostEqual(result["no_vig_second_probability"], 0.5)
        self.assertGreater(result["vig_percent"], 0)

    def test_outcome_order_does_not_change_named_price(self):
        outcomes = [{"name": "Away", "price": 2.2}, {"name": "Home", "price": 1.8}]
        result = two_way_market(outcomes, "Home", "Away")
        self.assertEqual(result["first_odds"], 1.8)
        self.assertEqual(result["second_odds"], 2.2)

    def test_rejects_missing_or_duplicate_outcomes(self):
        with self.assertRaises(ValueError):
            two_way_market([{"name": "Home", "price": 2.0}], "Home", "Away")
        with self.assertRaises(ValueError):
            two_way_market(
                [{"name": "Home", "price": 2.0}, {"name": "Home", "price": 2.1},
                 {"name": "Away", "price": 2.0}],
                "Home", "Away",
            )

    def test_rejects_invalid_odds(self):
        for odds in (1.0, 0, -2, float("nan"), float("inf")):
            with self.subTest(odds=odds), self.assertRaises(ValueError):
                two_way_market(
                    [{"name": "Home", "price": odds}, {"name": "Away", "price": 2.0}],
                    "Home", "Away",
                )

    def test_model_market_gap_and_expected_value_are_distinct(self):
        result = compare_model_to_market(0.55, 0.50, 2.0)
        self.assertAlmostEqual(result["model_market_gap"], 0.05)
        self.assertAlmostEqual(result["expected_value_per_unit"], 0.10)
        self.assertAlmostEqual(result["break_even_probability"], 0.50)

    def test_book_consensus_uses_median_and_best_prices(self):
        result = summarize_book_quotes([
            {"bookmaker": "A", "no_vig_first_probability": 0.52, "first_odds": 1.9, "second_odds": 2.0},
            {"bookmaker": "B", "no_vig_first_probability": 0.54, "first_odds": 2.05, "second_odds": 1.85},
            {"bookmaker": "C", "no_vig_first_probability": 0.56, "first_odds": 1.95, "second_odds": 2.1},
        ])
        self.assertEqual(result["book_count"], 3)
        self.assertEqual(result["quote_count"], 3)
        self.assertAlmostEqual(result["median_no_vig_first_probability"], 0.54)
        self.assertAlmostEqual(result["best_first_odds"], 2.05)
        self.assertAlmostEqual(result["best_second_odds"], 2.1)

    def test_book_consensus_rejects_empty_or_invalid_quotes(self):
        with self.assertRaises(ValueError):
            summarize_book_quotes([])
        with self.assertRaises(ValueError):
            summarize_book_quotes([
                {"bookmaker": "A", "no_vig_first_probability": 1.0, "first_odds": 2.0, "second_odds": 2.0}
            ])

    def test_rejects_invalid_probabilities(self):
        for probability in (0, 1, -0.1, float("nan")):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                compare_model_to_market(probability, 0.5, 2.0)


if __name__ == "__main__":
    unittest.main()
