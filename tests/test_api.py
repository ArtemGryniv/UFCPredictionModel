import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import API_PREFIX, create_app
from fighters import SNAPSHOT_PATH, FighterPredictor, build_catalog
from model_config import MODEL_PATH


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.snapshot = Path(cls.temp.name) / 'snapshots.json'
        if SNAPSHOT_PATH.exists():
            cls.snapshot.write_bytes(SNAPSHOT_PATH.read_bytes())
        else:
            build_catalog(cls.snapshot)
        cls.offline = FighterPredictor(cls.snapshot)
        cls.a = cls.offline.resolve('Jon Jones')['id']
        cls.b = cls.offline.resolve('Daniel Cormier')['id']

    def setUp(self):
        self.app = create_app(snapshot_path=self.snapshot)
        self.client = self.enterContext(TestClient(self.app))

    def post(self, a=None, b=None):
        return self.client.post(API_PREFIX + '/predictions', json={
            'fighter_a_id': self.a if a is None else a,
            'fighter_b_id': self.b if b is None else b,
        })

    def test_health_search_details_and_model(self):
        self.assertEqual(self.client.get(API_PREFIX + '/health').json()['status'], 'ready')
        search = self.client.get(API_PREFIX + '/fighters', params={'query': 'Bruno Silva'})
        self.assertEqual(search.status_code, 200)
        items = search.json()['items']
        self.assertEqual(len(items), 2)
        self.assertNotEqual(items[0]['id'], items[1]['id'])
        details = self.client.get(API_PREFIX + '/fighters/' + self.a)
        self.assertEqual(details.json()['fighter']['name'], 'Jon Jones')
        info = self.client.get(API_PREFIX + '/models/current').json()
        self.assertEqual(info['evaluation']['distinct_test_fights'], 1746)
        self.assertEqual(info['evaluation']['evaluation_rows'], 3492)
        self.assertEqual(info['split']['cutoff_date'], '2023-04-22')

    def test_prediction_matches_offline_and_swap(self):
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        offline = self.offline.predict(self.a, self.b)
        for key in ['fighter_a_probability', 'fighter_b_probability', 'features', 'data_through']:
            self.assertEqual(result[key], offline[key])
        reverse = self.post(self.b, self.a).json()
        self.assertAlmostEqual(result['fighter_a_probability'], reverse['fighter_b_probability'], places=12)
        self.assertAlmostEqual(result['fighter_a_probability'] + result['fighter_b_probability'], 1, places=12)
        self.assertEqual(result['evaluation_url'], API_PREFIX + '/models/current')

    def test_invalid_requests(self):
        for a, b, status, code in [
            (self.a, self.a, 422, 'identical_fighters'),
            ('0000000000000000', self.b, 404, 'unknown_fighter'),
            ('Jon Jones', self.b, 422, 'validation_error'),
        ]:
            with self.subTest(a=a):
                response = self.post(a, b)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()['detail']['code'], code)
        for payload in [{}, {'fighter_a_id': self.a},
                        {'fighter_a_id': self.a, 'fighter_b_id': self.b, 'extra': 1}]:
            self.assertEqual(self.client.post(API_PREFIX + '/predictions', json=payload).status_code, 422)
        self.assertEqual(self.client.get(API_PREFIX + '/fighters?limit=0').status_code, 422)
        self.assertEqual(self.client.get(API_PREFIX + '/fighters/0000000000000000').status_code, 404)
        self.assertEqual(self.client.get(API_PREFIX + '/fighters?query=NoSuchFighter').json()['items'], [])

    def test_missing_data_and_insufficient_history(self):
        fighters = self.app.state.predictor.fighters.values()
        insufficient = next(f for f in fighters if not f['prediction_eligible'])
        response = self.post(insufficient['id'])
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['detail']['code'], 'insufficient_history')
        missing = next(f for f in fighters if f['prediction_eligible'] and f['stats']['reach_inches'] is None)
        response = self.post(missing['id'])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()['fighter_a']['stats']['reach_inches'])
        self.assertIn('missing_reach_inches', response.json()['fighter_a']['data_quality_flags'])

    def test_resources_loaded_once_and_no_training_or_raw_reads(self):
        with patch('api.FighterPredictor', wraps=FighterPredictor) as loader, \
             patch('pandas.read_csv', side_effect=AssertionError('No CSV reads')), \
             patch('sklearn.pipeline.Pipeline.fit', side_effect=AssertionError('No training')):
            app = create_app(snapshot_path=self.snapshot)
            with TestClient(app) as client:
                for _ in range(3):
                    response = client.post(API_PREFIX + '/predictions', json={
                        'fighter_a_id': self.a, 'fighter_b_id': self.b})
                    self.assertEqual(response.status_code, 200)
                self.assertEqual(loader.call_count, 1)
            self.assertIsNone(app.state.predictor)

    def test_docs_and_cors(self):
        self.assertEqual(self.client.get('/docs').status_code, 200)
        schema = self.client.get('/openapi.json').json()
        self.assertIn(API_PREFIX + '/predictions', schema['paths'])
        headers = {'Origin': 'http://localhost:5173', 'Access-Control-Request-Method': 'POST',
                   'Access-Control-Request-Headers': 'content-type'}
        response = self.client.options(API_PREFIX + '/predictions', headers=headers)
        self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')
        headers['Origin'] = 'https://unlisted.example'
        self.assertNotIn('access-control-allow-origin',
                         self.client.options(API_PREFIX + '/predictions', headers=headers).headers)

    def test_not_ready_outside_lifespan(self):
        with TestClient(create_app(snapshot_path=self.snapshot)) as client:
            client.app.state.predictor = None
            self.assertEqual(client.get(API_PREFIX + '/health').status_code, 503)

    def test_startup_rejects_missing_or_mismatched_artifacts(self):
        with self.assertRaisesRegex(RuntimeError, 'Unable to load serving artifacts'):
            with TestClient(create_app(snapshot_path=Path(self.temp.name) / 'absent.json')):
                pass
        metadata = json.loads(MODEL_PATH.with_name('metadata.json').read_text())
        for field, value in [('feature_order', []), ('artifact', {'sha256': 'wrong'}),
                             ('feature_version', 'wrong')]:
            altered = {**metadata, field: value}
            path = Path(self.temp.name) / 'bad_metadata.json'
            path.write_text(json.dumps(altered))
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                with TestClient(create_app(snapshot_path=self.snapshot, metadata_path=path)):
                    pass


if __name__ == '__main__':
    unittest.main()
