"""Load numeric weights and TF-IDF statistics without unpickling Python objects."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "linear.json"
SCHEMA = "headline-tfidf-en-v1"


class Predictor:
    def __init__(self, path=DEFAULT_MODEL):
        data = Path(path).read_bytes()
        self.version = hashlib.sha256(data).hexdigest()[:12]
        state = json.loads(data)
        if state["schema"] != SCHEMA or state["labels"] != ["FAKE", "REAL"]:
            raise ValueError("Unexpected model schema or label order")
        self.terms = state["terms"]
        self.weights = np.array(state["coefficients"], dtype=float)
        self.intercept = float(state["intercept"])
        idf = np.array(state["idf"], dtype=float)
        size = len(self.terms)
        if (
            not size
            or len(set(self.terms)) != size
            or self.weights.shape != (size,)
            or idf.shape != (size,)
            or not np.isfinite(self.weights).all()
            or not np.isfinite(self.intercept)
            or not np.isfinite(idf).all()
            or (idf <= 0).any()
        ):
            raise ValueError("Invalid feature dimensions or values")
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            vocabulary={term: i for i, term in enumerate(self.terms)},
        )
        self.vectorizer.idf_ = idf
        self.train_rows = int(state["train_rows"])

    def predict(self, text):
        features = self.vectorizer.transform([text])
        if not features.nnz:
            return {
                "label": "ABSTAIN",
                "margin": None,
                "matched_terms": 0,
                "contributions": [],
            }
        parts = features.data * self.weights[features.indices]
        margin = float((features @ self.weights)[0] + self.intercept)
        top = np.argsort(-np.abs(parts), kind="stable")[:5]
        return {
            "label": "REAL" if margin > 0 else "FAKE",
            "margin": round(margin, 6),
            "matched_terms": int(features.nnz),
            "contributions": [
                {
                    "term": self.terms[features.indices[i]],
                    "weight": round(float(parts[i]), 6),
                }
                for i in top
            ],
        }
