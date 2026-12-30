import unittest

import pandas as pd

from src.model import load_data, split_data, unique_titles


class TitleTests(unittest.TestCase):
    def test_normalization_and_conflicting_labels(self):
        raw = pd.DataFrame({"title": [" A   B", "a b", "x", "X", "", None],
                            "real": [1, 1, 0, 1, 0, 1]})
        clean = unique_titles(raw)
        self.assertEqual(clean.key.tolist(), ["a b"])
        self.assertEqual(clean.real.tolist(), [1])

    def test_dataset_split(self):
        train, test = split_data(load_data())
        self.assertTrue(train.key.is_unique and test.key.is_unique)
        self.assertTrue(set(train.key).isdisjoint(test.key))
        for part in (train, test):
            self.assertEqual(set(part.real), {0, 1})


if __name__ == "__main__":
    unittest.main()
