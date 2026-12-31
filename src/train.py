"""Export just the first domain fold's linear model after checking score parity."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from .benchmark import prepare, splits
from .inference import DEFAULT_MODEL, SCHEMA, Predictor
from .model import classifiers, load_data


def train(output):
    rows = prepare(load_data(domains=True))
    train_idx, test_idx = next(splits(rows, "domain"))
    train, test = rows.iloc[train_idx], rows.iloc[test_idx]
    if not set(train.group).isdisjoint(test.group):
        raise ValueError("Shared training and test domains")
    vectorizer = TfidfVectorizer(stop_words="english")
    x_train = vectorizer.fit_transform(train.title)
    model = classifiers()["Balanced logistic regression"]
    model.fit(x_train, train.real)
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected label order")

    state = {
        "schema": SCHEMA,
        "labels": ["FAKE", "REAL"],
        "train_rows": len(train),
        "terms": vectorizer.get_feature_names_out().tolist(),
        "idf": vectorizer.idf_.tolist(),
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate = output.with_suffix(".tmp")
    candidate.write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
    restored = Predictor(candidate)
    original = model.decision_function(vectorizer.transform(test.title))
    deployed = (
        restored.vectorizer.transform(test.title) @ restored.weights
        + restored.intercept
    )
    np.testing.assert_allclose(deployed, original, rtol=1e-10, atol=1e-10)
    candidate.replace(output)
    print(
        f"Model {restored.version} trained on {len(train)} rows. "
        f"Verified {len(test)} held-out decision scores."
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", model)]), test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.out)
