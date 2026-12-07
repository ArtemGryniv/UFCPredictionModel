import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fighters import FighterPredictor, build_snapshots, matchup_features
from inspect_data import prepare_data
from model_config import FEATURE_COLUMNS, PROJECT_ROOT


class FighterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prepare_data()
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        catalog = build_snapshots(
            cls.data['profiles'], cls.data['appearances'],
            as_of=cls.data['appearances'].DATE.max() + pd.Timedelta(days=1),
        )
        path = Path(temporary.name) / 'snapshots.json'
        path.write_text(json.dumps(catalog, allow_nan=False))
        cls.service = FighterPredictor(path)

    def test_refactor_preserves_existing_training_data(self):
        expected = pd.read_csv(PROJECT_ROOT / 'data/processed/phase1_model_data.csv')
        actual = self.data['model_data'].copy()
        for column in actual.select_dtypes(include=['datetime']).columns:
            actual[column] = actual[column].dt.strftime('%Y-%m-%d')
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected,
                                      check_dtype=False, rtol=1e-12, atol=1e-12)

    def test_historical_snapshots_match_training_features(self):
        data = self.data['model_data']
        for position in [0, len(data) // 2, len(data) - 1]:
            bout = data.iloc[position]
            snapshot = build_snapshots(self.data['profiles'], self.data['appearances'], as_of=bout['DATE'])
            fighters = {f['label']: f for f in snapshot['fighters']}
            features = matchup_features(fighters[bout['FIGHTER_A_KEY']], fighters[bout['FIGHTER_B_KEY']])
            actual = [np.nan if features[name] is None else features[name] for name in FEATURE_COLUMNS]
            np.testing.assert_allclose(actual, bout[list(FEATURE_COLUMNS)].to_numpy(dtype=float),
                                       equal_nan=True, rtol=0, atol=1e-12)

    def test_future_and_same_day_results_cannot_change_snapshot(self):
        cutoff = pd.Timestamp('2023-04-22')
        appearances = self.data['appearances']
        before = appearances[appearances.DATE < cutoff]
        first = build_snapshots(self.data['profiles'], before, as_of=cutoff)
        second = build_snapshots(self.data['profiles'], appearances, as_of=cutoff)
        self.assertEqual(first, second)

    def test_missing_profiles_are_reported(self):
        unknown = set(self.data['appearances'].FIGHTER_KEY) - set(self.data['profiles'].FIGHTER_KEY)
        self.assertEqual(set(self.service.catalog['excluded_profiles']), unknown)
        self.assertEqual(self.service.catalog['excluded_appearance_count'],
                         int(self.data['appearances'].FIGHTER_KEY.isin(unknown).sum()))

    def test_latest_snapshot_includes_last_results_and_nc_appearances(self):
        appearances = self.data['appearances']
        grouped = appearances.groupby('FIGHTER_KEY')
        for fighter in self.service.fighters.values():
            history = grouped.get_group(fighter['label'])
            self.assertEqual(fighter['stats']['prior_fights'], int(history.DECISIVE.sum()))
            self.assertEqual(fighter['stats']['prior_wins'], int(history.WIN.sum()))
            self.assertEqual(fighter['last_fight_date'], history.DATE.max().date().isoformat())
        self.assertEqual(self.service.catalog['feature_as_of'],
                         (appearances.DATE.max() + pd.Timedelta(days=1)).date().isoformat())

    def test_real_fighter_lookup_swap_and_no_raw_data_reads(self):
        with patch('pandas.read_csv', side_effect=AssertionError('No history reads at inference')):
            result = self.service.predict('Jon Jones', 'Daniel Cormier')
            reverse = self.service.predict('Daniel Cormier', 'Jon Jones')
        self.assertAlmostEqual(result['fighter_a_probability'], reverse['fighter_b_probability'], places=12)
        self.assertAlmostEqual(result['fighter_a_probability'] + result['fighter_b_probability'], 1, places=12)
        self.assertEqual(self.service.resolve(result['fighter_a']['id'])['name'], 'Jon Jones')
        json.dumps(result, allow_nan=False)

    def test_duplicate_names_invalid_selection_and_insufficient_history(self):
        matches = self.service.search('Bruno Silva')
        self.assertEqual(len(matches), 2)
        self.assertNotEqual(matches[0]['id'], matches[1]['id'])
        for first, second in [('Bruno Silva', 'Jon Jones'), ('not a fighter', 'Jon Jones'),
                              ('Jon Jones', 'Jon Jones')]:
            with self.assertRaises(ValueError):
                self.service.predict(first, second)
        fighter = self.service.resolve('Jon Jones')
        with patch.dict(fighter, prediction_eligible=False):
            with self.assertRaisesRegex(ValueError, 'Insufficient history'):
                self.service.predict('Jon Jones', 'Daniel Cormier')


if __name__ == '__main__':
    unittest.main()
