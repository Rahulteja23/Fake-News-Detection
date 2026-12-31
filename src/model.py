"""Compare headline classifiers on an exact-title-disjoint holdout."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ARCHIVE = Path(__file__).resolve().parents[1] / "dataset.zip"


def load_data(path=ARCHIVE, *, domains=False):
    with ZipFile(path) as archive, archive.open("dataset/FakeNewsNet.csv") as fp:
        columns = ["title", "real"]
        if domains:
            columns.append("source_domain")
        return pd.read_csv(fp, usecols=columns)


def unique_titles(data):
    """Keep one observation per normalized headline, dropping conflicting labels."""
    rows = data.dropna(subset=["title", "real"]).copy()
    rows["key"] = rows.title.str.casefold().str.split().str.join(" ")
    rows = rows[rows.key.ne("")]
    consistent = rows.groupby("key")["real"].transform("nunique").eq(1)
    return rows[consistent].drop_duplicates("key")


def split_data(data):
    rows = unique_titles(data)
    return train_test_split(rows, stratify=rows.real, test_size=0.2, random_state=42)


def classifiers():
    return {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Multinomial NB": MultinomialNB(),
        "Balanced logistic regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
    }


def main(plot=False):
    data = load_data()
    train, test = split_data(data)
    print(f"Loaded {len(data)} rows. Train {len(train)}, test {len(test)}.")
    print("Shared normalized titles:", len(set(train.key) & set(test.key)))
    models = classifiers()
    for name, classifier in models.items():
        model = make_pipeline(TfidfVectorizer(stop_words="english"), classifier)
        model.fit(train.title, train.real)
        predicted = model.predict(test.title)
        print(
            f"\n{name} | accuracy {accuracy_score(test.real, predicted):.4f} | "
            f"macro-F1 {f1_score(test.real, predicted, average='macro'):.4f} | "
            f"fake recall {recall_score(test.real, predicted, pos_label=0):.4f}"
        )
        print(
            classification_report(
                test.real,
                predicted,
                labels=[0, 1],
                target_names=["FAKE", "REAL"],
                zero_division=0,
            )
        )
        matrix = confusion_matrix(test.real, predicted, labels=[0, 1])
        print(matrix)
        if plot:
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay

            ConfusionMatrixDisplay(matrix, display_labels=["FAKE", "REAL"]).plot(
                cmap="Blues"
            )
            plt.title(name)
            plt.tight_layout()
            plt.show()
            plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot", action="store_true", help="Display confusion matrices"
    )
    main(parser.parse_args().plot)
