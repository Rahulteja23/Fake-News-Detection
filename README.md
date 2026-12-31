# Headline lab

**[Try the deployed model](https://headline-lab-rahulteja23.vercel.app/)** · [Health check](https://headline-lab-rahulteja23.vercel.app/api/health) · [Daily checks](https://github.com/Rahulteja23/Fake-News-Detection/actions/workflows/monitor.yml) · [Retraining](https://github.com/Rahulteja23/Fake-News-Detection/actions/workflows/retrain.yml) · [Operations guide](ops/README.md)

Use public examples on the hosted service. For local inference, the offline demo below runs entirely in your browser.

**Does a neural network beat a linear model on headlines from new domains?** In this experiment, class-balanced logistic regression reached **0.750 macro-F1** on unseen source domains. A small PyTorch text CNN scored **0.682**. The local demo uses the linear model and shows which terms drive its predictions.

**[Download the offline demo](results/HeadlineLab.zip?raw=true)** · Unzip the file and open `HeadlineLab.html` in a modern browser. Try your own headline or select **Unknown words** to see the model abstain. Inference runs on your device. You need no installation, account or network connection after downloading.

[Evaluation code](src/benchmark.py) · [All ten folds](results/benchmark.json) · [PyTorch model](src/cnn.py) · [FastAPI service](src/api.py) · [Tests](test_evaluation.py)

![The running demo shows the predicted dataset label, a signed margin and the five words with the largest contributions.](results/demo.png)

This is an experiment in text classification. The labels come from a dataset. A model reading a headline alone cannot check its claims against evidence.

## What changed when the source domains were held out?

Each model received the same 21,266 headlines under two five-fold splits. Every row was a test case once per split. Macro-F1 gives equal weight to the two classes. The last three columns describe the harder domain split.

| Model | Random macro-F1 | Domain macro-F1 | Domain accuracy | FAKE recall | REAL labelled FAKE |
|---|---:|---:|---:|---:|---:|
| Majority class | 0.434 | 0.434 | 76.78% | 0.00% | 0 |
| Multinomial Naive Bayes | 0.638 | 0.635 | 81.49% | 24.20% | 194 |
| **Balanced logistic regression** | **0.758** | **0.750** | **80.96%** | **69.28%** | **2,532** |
| Text CNN | 0.703 | 0.682 | 73.34% | 71.39% | 4,257 |

Naive Bayes had the highest accuracy but missed 3,743 of 4,938 FAKE-labelled rows. Compared with logistic regression, the CNN recovered 104 additional FAKE examples and falsely flagged 1,725 additional REAL examples. This trade-off matters if every flag takes human time to review.

## Run the API locally

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -m src.train
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [the demo](http://127.0.0.1:8000/) or [the API explorer](http://127.0.0.1:8000/docs). No model key is needed. The first training command reads the bundled ZIP directly. Leave the generated `artifacts/` directory out of Git.

- `GET /health` reports the model version and number of training rows.
- `POST /predict` accepts a JSON body such as `{"text":"Local team wins national title"}`. It returns the predicted dataset label, signed decision margin and up to five TF-IDF contributions.
- If no terms match, the API returns `ABSTAIN`. Blanks and inputs over 300 characters are rejected. A positive margin favours REAL. The margin is uncalibrated.

### Container option

```bash
docker build -t headline-lab .
docker run --rm -p 127.0.0.1:8000:8000 headline-lab
```

The build stage trains the linear model. The final image runs as a non-root user and contains the API, demo and exported JSON weights. The archive and PyTorch stay outside the runtime image.

## Verify the offline demo

The [browser scorer](src/offline.js) uses the same vocabulary, IDF values, coefficients and intercept as the API. It counts words, applies TF-IDF and L2 normalization, then ranks the terms by their absolute contribution. Only the fitted parameters and interface ship in the [ZIP](results/HeadlineLab.zip). No training rows are included.

After training the model above, use Python 3.12 and Node.js (tested with Node 24) to run

```bash
python -m src.check_offline
python -m src.offline
```

The [comparison](src/check_offline.py) checks the bundled page against its source and compares JavaScript with Python on all 4,253 held-out titles and four edge cases. It checks labels, matched terms, margins within 0.00001 and the bundled model's five strongest contributions. The second command builds a fresh `artifacts/HeadlineLab.zip`. Browser and Python Unicode handling may differ on inputs outside this sample.

## Repeat the comparison

```bash
python -m src.benchmark
```

This runs the three classical baselines. To include the CNN on a Linux or Windows CPU installation, also run

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python -m src.benchmark --cnn
```

Results go to `artifacts/benchmark.json`. Compare them with the [reference report](results/benchmark.json), which records software versions, the archive checksum, class order, fold sizes, domain overlaps and confusion matrices. The optional neural-network test skips when PyTorch is absent. Scores can vary across platforms.

## Evaluation protocol

1. Read 23,196 rows from the [included FakeNewsNet archive](dataset.zip). Normalize case and whitespace, remove conflicting labels and keep one row per normalized title. This leaves 21,593 titles. Exclude the 327 without a source domain in **both** comparisons.
2. Use the suffix snapshot bundled with tldextract, including private suffixes. Group hostnames by registrable domain, falling back to the host for addresses without a suffix. The result has 2,202 groups. Domains are used only for splitting.
3. Compare stratified random folds with stratified domain-grouped folds. Random folds shared 564–590 domains across training and test partitions. Each grouped fold shared zero. The [split checks](test_evaluation.py) also verify title separation and full coverage.
4. Fit the TF-IDF vocabulary or CNN tokens inside each training fold. The CNN uses 48-dimensional embeddings, 32 filters per kernel width (2, 3 and 4), max pooling, dropout and weighted cross-entropy for three epochs. Each fold starts from scratch.
5. Pool the held-out predictions before calculating scores. Confusion matrices use true labels as rows and predicted labels as columns, ordered FAKE, REAL.

The demo exports the first grouped fold’s linear model, trained on 17,013 rows. [The exporter](src/train.py) checks all 4,253 held-out margins against scikit-learn before replacing the local artifact. The table evaluates the original classifiers, before the demo's zero-feature abstention rule.

**Limits.** Domains can share ownership and syndicated stories. Near-duplicates and time effects remain possible. The comparison uses one CNN configuration and one seed schedule. A new time-based test set would be needed to assess future drift. The original project identifies the dataset as FakeNewsNet from Kaggle.

The earlier [80/20 experiment](src/model.py) remains available with `python src/model.py`. It includes rows with missing domains, so its results answer a different question.

Rahul Teja Kotta · B.Tech CSE (Artificial Intelligence)
