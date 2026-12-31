import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src.api import create_app
from src.inference import SCHEMA, Predictor


class ServiceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fixture.json"
        self.state = {
            "schema": SCHEMA,
            "labels": ["FAKE", "REAL"],
            "terms": ["rumour", "report"],
            "idf": [1.0, 1.0],
            "coefficients": [-1.0, 2.0],
            "intercept": -0.25,
            "train_rows": 8,
        }
        self.path.write_text(json.dumps(self.state), encoding="utf-8")
        self.client = self.enterContext(TestClient(create_app(self.path)))

    def test_demo_and_health(self):
        self.assertIn("Headline lab", self.client.get("/").text)
        health = self.client.get("/health").json()
        self.assertEqual(health["status"], "ready")
        self.assertEqual(health["train_rows"], 8)
        result = self.client.post("/predict", json={"text": "report"}).json()
        self.assertEqual(result["model_version"], health["model_version"])

    def test_directions_and_intercept(self):
        for title, expected, margin in [
            ("Rumour", "FAKE", -1.25),
            ("REPORT", "REAL", 1.75),
        ]:
            with self.subTest(title=title):
                result = self.client.post("/predict", json={"text": title}).json()
                self.assertEqual(result["label"], expected)
                self.assertAlmostEqual(result["margin"], margin)
                self.assertAlmostEqual(
                    result["contributions"][0]["weight"] - 0.25, margin
                )

    def test_abstains_without_features(self):
        result = self.client.post("/predict", json={"text": "Unseenword"}).json()
        self.assertEqual(result["label"], "ABSTAIN")
        self.assertIsNone(result["margin"])
        self.assertEqual(result["contributions"], [])

    def test_rejects_bad_requests(self):
        for payload in [
            {},
            {"text": "  "},
            {"text": "x" * 301},
            {"text": 7},
            {"text": "report", "unexpected": "value"},
        ]:
            self.assertEqual(
                self.client.post("/predict", json=payload).status_code, 422
            )

    def test_invalid_artifacts_fail_early(self):
        for change in [
            {"labels": ["REAL", "FAKE"]},
            {"idf": [1]},
            {"coefficients": [1, float("inf")]},
        ]:
            self.path.write_text(json.dumps(self.state | change), encoding="utf-8")
            with self.assertRaises(ValueError):
                Predictor(self.path)
