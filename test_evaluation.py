import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark import FOLDS, prepare, score, splits
from src.model import ARCHIVE, load_data


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = prepare(load_data(domains=True))
        cls.report = json.loads(
            (Path(__file__).parent / "results" / "benchmark.json").read_text(
                encoding="utf-8"
            )
        )

    def test_registrable_domain_and_missing_host(self):
        sample = pd.DataFrame(
            {
                "title": ["first", "second", "third", "fourth"],
                "real": [0, 1, 1, 0],
                "source_domain": [
                    "www.site.co.uk",
                    "sports.site.co.uk.",
                    "www.other.co.uk",
                    None,
                ],
            }
        )
        self.assertEqual(
            prepare(sample).group.tolist(), ["site.co.uk", "site.co.uk", "other.co.uk"]
        )

    def test_domain_folds_are_disjoint_and_complete(self):
        seen = np.zeros(len(self.rows), dtype=int)
        for train, test in splits(self.rows, "domain"):
            a, b = self.rows.iloc[train], self.rows.iloc[test]
            self.assertTrue(set(a.key).isdisjoint(b.key))
            self.assertTrue(set(a.group).isdisjoint(b.group))
            self.assertEqual(set(b.real), {0, 1})
            seen[test] += 1
        np.testing.assert_array_equal(seen, np.ones_like(seen))

    def test_stored_result_accounting(self):
        self.assertEqual(
            hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            self.report["archive_sha256"],
        )
        self.assertEqual(len(self.rows), self.report["evaluated_rows"])
        self.assertEqual(self.rows.group.nunique(), self.report["domains"])
        for name in ("random", "domain"):
            result = self.report[name]
            self.assertEqual(len(result["folds"]), FOLDS)
            if name == "domain":
                self.assertTrue(
                    all(fold["shared_domains"] == 0 for fold in result["folds"])
                )
            for model, scores in result["pooled"].items():
                matrices = [
                    fold["scores"][model]["confusion_matrix"]
                    for fold in result["folds"]
                ]
                total = np.sum(matrices, axis=0)
                np.testing.assert_array_equal(total, scores["confusion_matrix"])
                np.testing.assert_array_equal(
                    total.sum(axis=1), np.bincount(self.rows.real)
                )
                actual, predicted = np.indices((2, 2)).reshape(2, -1)
                self.assertEqual(
                    score(
                        np.repeat(actual, total.ravel()),
                        np.repeat(predicted, total.ravel()),
                    ),
                    scores,
                )

    def test_recall_uses_fake_as_positive(self):
        self.assertEqual(score([0, 0, 1], [0, 1, 1])["fake_recall"], 0.5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class CnnTests(unittest.TestCase):
    def test_unseen_words_and_short_sequences(self):
        import torch

        from src.cnn import PAD, UNKNOWN, TextCNN, encode, vocabulary

        vocab = vocabulary(["one two", "one three"])
        tokens = encode(["four", "one", ""], vocab)
        self.assertEqual(tokens[0, 0].item(), UNKNOWN)
        self.assertEqual(tokens[1, 1].item(), PAD)
        net = TextCNN(len(vocab) + 2).eval()
        outputs = net(tokens)
        self.assertEqual(outputs.shape, (3, 2))
        self.assertTrue(torch.isfinite(outputs).all())
