import sys
import unittest
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model
from supplementary_code.analyze_shap import load_frozen, validation_rounds


class ShapValidationTests(unittest.TestCase):
    def test_validation_rounds_cover_the_frozen_seasons_only(self):
        record, _, _ = model.read_frozen()
        rounds = validation_rounds(record["validation_seasons"])
        self.assertEqual(Counter(season for season, _ in rounds),
                         {season: 33 for season in record["validation_seasons"]})
        self.assertEqual(rounds[0], ("2022-2023", date(2022, 10, 9)))
        self.assertEqual(rounds[-1], ("2024-2025", date(2025, 5, 18)))
        self.assertTrue(all(reference.weekday() == 6 for _, reference in rounds))
        self.assertEqual(max(reference for _, reference in rounds) + timedelta(weeks=3), date(2025, 6, 8))

    def test_invalid_or_duplicate_validation_seasons_are_rejected(self):
        for seasons in (["2022-2024"], ["2022-2023", "2022-2023"]):
            with self.subTest(seasons=seasons), self.assertRaises(ValueError):
                validation_rounds(seasons)

    def test_load_frozen_uses_current_runtime_paths(self):
        loaded, config, record = load_frozen(model.HERE)
        self.assertIs(loaded, model)
        self.assertEqual(len(loaded.FEATURE_NAMES), 22)
        self.assertEqual(config.num_boost_round, 200)
        self.assertEqual(record["selected_candidate"], "f05")


if __name__ == "__main__":
    unittest.main()
