# How much can a headline tell us?

This experiment predicts the binary labels in FakeNewsNet from headline text alone. It cannot verify a claim against evidence. The interesting result is that two models with almost identical accuracy make very different mistakes.

## Results

On 4,319 held-out titles, including 1,039 labelled FAKE and 3,280 labelled REAL, the models produced the following scores.

| TF-IDF classifier | Accuracy | Macro-F1 | FAKE recall | REAL titles flagged as FAKE |
|---|---:|---:|---:|---:|
| Majority baseline | 75.94% | 0.4316 | 0% | 0 |
| Multinomial Naive Bayes | 82.10% | 0.6719 | 30.51% | 51 |
| Class-balanced logistic regression | 82.01% | 0.7663 | 70.74% | 473 |

Logistic regression found 735 of the 1,039 FAKE-labelled titles, compared with 317 for Naive Bayes. It also flagged 422 more REAL-labelled titles. A review team would need to weigh the cost of missed items against the time spent checking false alarms.

## Reproduce

Run from the repository root in a fresh Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python src/model.py
```

Add `--plot` to display the confusion matrices. The script reads [the bundled archive](dataset.zip) directly. No extraction is needed.

## Evaluation design

1. Read the title and label from 23,196 rows. Normalize case and whitespace for duplicate detection. Drop ambiguous title groups with conflicting labels, then retain one row per remaining title.
2. Stratify the 21,593 retained rows by label into 17,274 training and 4,319 test examples with seed 42. The [tests](test_model.py) verify zero normalized-title overlap.
3. Fit each TF-IDF vocabulary on the training data only. Use the same test titles for all three models. Matrices use actual labels as rows, predictions as columns, ordered FAKE then REAL.

A random split can still share publishers, topics and near-duplicate stories across sets. A stronger follow-up would hold out entire publishers and measure how much performance transfers to new sources.

## Attribution

Rahul Teja Kotta · B.Tech CSE (Artificial Intelligence). The original project identifies the bundled dataset as FakeNewsNet from Kaggle.
