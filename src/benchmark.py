"""Compare random and domain-grouped folds on identical, deduplicated rows."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .model import ARCHIVE, classifiers, load_data, unique_titles

FOLDS = 5
SEED = 42
PROTOCOLS = ("random", "domain")
CNN = "TextCNN"


def prepare(data):
    # Freeze the public suffix rules to the snapshot in the pinned package.
    extract = tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
    )
    rows = unique_titles(data).dropna(subset=["source_domain"]).copy()
    host = rows.source_domain.str.strip().str.lower().str.rstrip(".")
    rows["group"] = host.map(lambda h: extract(h).top_domain_under_public_suffix or h)
    return rows[rows.group.ne("")].reset_index(drop=True)


def splits(rows, protocol):
    if protocol == "domain":
        return StratifiedGroupKFold(FOLDS).split(rows, rows.real, rows.group)
    if protocol == "random":
        return StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(
            rows, rows.real
        )
    raise ValueError(f"Unknown protocol {protocol}")


def score(actual, predicted):
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 6),
        "macro_f1": round(float(f1_score(actual, predicted, average="macro")), 6),
        "fake_recall": round(float(recall_score(actual, predicted, pos_label=0)), 6),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
    }


def evaluate(rows, protocol, include_cnn):
    predictions = {}
    summaries = []
    seen = np.zeros(len(rows), dtype=int)
    for fold, (train_idx, test_idx) in enumerate(splits(rows, protocol), 1):
        train, test = rows.iloc[train_idx], rows.iloc[test_idx]
        overlap = len(set(train.group) & set(test.group))
        if not set(train.key).isdisjoint(test.key) or (
            protocol == "domain" and overlap
        ):
            raise ValueError(f"Split leakage in fold {fold}")
        if train.real.nunique() != 2 or test.real.nunique() != 2:
            raise ValueError(f"Missing label in fold {fold}")
        seen[test_idx] += 1
        vectorizer = TfidfVectorizer(stop_words="english")
        x_train = vectorizer.fit_transform(train.title)
        x_test = vectorizer.transform(test.title)
        models = classifiers()
        outputs = {
            name: model.fit(x_train, train.real).predict(x_test)
            for name, model in models.items()
        }
        if include_cnn:
            from .cnn import predict

            outputs[CNN] = predict(train, test.title, seed=SEED + fold)
        fold_scores = {}
        for name, labels in outputs.items():
            if name not in predictions:
                predictions[name] = np.full(len(rows), -1, dtype=int)
            predictions[name][test_idx] = labels
            fold_scores[name] = score(test.real, labels)
        summaries.append(
            {
                "fold": fold,
                "train_rows": len(train),
                "test_rows": len(test),
                "test_domains": test.group.nunique(),
                "shared_domains": overlap,
                "scores": fold_scores,
            }
        )
        print(
            protocol,
            fold,
            {k: v["macro_f1"] for k, v in fold_scores.items()},
            flush=True,
        )
    if not np.all(seen == 1) or any((p < 0).any() for p in predictions.values()):
        raise ValueError(
            "Every headline must receive one held-out prediction per model"
        )
    return {
        "pooled": {name: score(rows.real, p) for name, p in predictions.items()},
        "folds": summaries,
    }


def run(include_cnn):
    data = load_data(domains=True)
    rows = prepare(data)
    packages = ["numpy", "scipy", "pandas", "scikit-learn", "tldextract"]
    if include_cnn:
        packages.append("torch")
    result = {
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in packages},
        "raw_rows": len(data),
        "unique_titles": len(unique_titles(data)),
        "evaluated_rows": len(rows),
        "domains": rows.group.nunique(),
        "labels": ["FAKE", "REAL"],
        "seed": SEED,
        "folds": FOLDS,
    }
    for protocol in PROTOCOLS:
        result[protocol] = evaluate(rows, protocol, include_cnn)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cnn", action="store_true", help="Include optional CPU PyTorch model"
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmark.json"))
    args = parser.parse_args()
    results = run(args.cnn)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.out)
